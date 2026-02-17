import os
import time
import json
import pandas as pd
import asyncio
import aiohttp
import google.generativeai as genai
from flask import Flask, render_template, request, Response, stream_with_context
import io
import csv

# Cargar variables de entorno si existen (para desarrollo local)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

app = Flask(__name__)

# --- CONFIGURACIÓN DE GOOGLE ---
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("⚠️ ADVERTENCIA: No se encontró la variable de entorno GOOGLE_API_KEY.")
else:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
    except Exception as e:
        print(f"Error configurando API Key: {e}")

# Configuración del Modelo Gemini 1.5 Flash
generation_config = {
    "temperature": 0.0,
    "response_mime_type": "application/json",
}

# Inicialización diferida del modelo
model = None

# Config por defecto antigua (fallback)
DEFAULT_SCHEMA = [
    {"name": "es_medidor", "label": "¿Es Medidor?", "desc": "¿Es una foto de un medidor? (Sí/No)"},
    {"name": "lectura", "label": "Lectura", "desc": "Lectura del medidor"},
    {"name": "tipo", "label": "Tipo", "desc": "Tipo de medidor"},
    {"name": "anomalia", "label": "Observaciones", "desc": "Anomalías visibles"}
]

def get_model():
    global model
    if model is None and GOOGLE_API_KEY:
        # Usamos el modelo más reciente recomendado
        model = genai.GenerativeModel(
            "gemini-2.5-flash",
            generation_config=generation_config
        )
    
    if not model:
        # This block was added by the user's instruction, but its body is missing.
        # Assuming it's meant to be an additional check or a placeholder for future logic.
        # For now, it will just pass to maintain syntactical correctness.
        pass 
    return model

# --- CONFIGURACIÓN DE CONCURRENCIA ---
try:
    MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", 5))
except ValueError:
    MAX_CONCURRENCY = 5

async def process_single_row(session, row, col_url, semaphore, schema_list):
    """Procesa una sola fila: descarga imagen -> analiza con Gemini -> devuelve resultado"""
    async with semaphore:
        raw_url = str(row.get(col_url, '')).strip()
        orden = row.get('ord_id', 'N/A')
        
        # 1. Corregir URL
        if raw_url and not raw_url.startswith(('http://', 'https://')):
            url = 'https://' + raw_url
        else:
            url = raw_url

        # Inicializar resultado con ID, URL, Estado y campos vacíos del esquema
        resultado = {
            'ID Orden': orden,
            'URL': url,
            'Estado': 'Pendiente'
        }
        for field in schema_list:
            resultado[field['label']] = 'N/A' # Inicializar columnas dinámicas

        if len(url) < 10:
            resultado['Estado'] = "URL Inválida"
            return resultado

        # Obtener modelo global
        local_model = get_model()
        if not local_model:
            resultado['Estado'] = "Error: API Key no configurada"
            return resultado

        try:
            # 2. Descargar imagen (Async)
            timeout = aiohttp.ClientTimeout(total=15)
            async with session.get(url, timeout=timeout, ssl=False) as resp:
                if resp.status == 200:
                    image_bytes = await resp.read()
                    
                    # 3. Construir Prompt Dinámico
                    # Construimos un texto que le dice a la IA qué campos extraer basándonos en el esquema
                    prompt_text = "Analiza la imagen y extrae la siguiente información en formato JSON estricto. Usa exactamente estas claves:\n"
                    for field in schema_list:
                        safe_key = field.get('label', field.get('name')) # Usamos el label como clave del JSON para mapeo directo
                        instruccion = field.get('desc', 'Extraer valor')
                        prompt_text += f"- '{safe_key}': {instruccion}\n"
                    
                    try:
                        # Retry logic
                        retries = 2
                        response = None
                        for attempt in range(retries + 1):
                            try:
                                prompt_parts = [
                                    prompt_text, 
                                    {"mime_type": "image/jpeg", "data": image_bytes}
                                ]
                                response = await local_model.generate_content_async(prompt_parts)
                                break
                            except Exception as e:
                                if attempt == retries: raise e
                                await asyncio.sleep(1)

                        if response and response.text:
                            text_resp = response.text
                            # Limpieza básica por si el modelo envuelve en ```json ... ```
                            if "```json" in text_resp:
                                text_resp = text_resp.replace("```json", "").replace("```", "")
                            
                            try:
                                datos = json.loads(text_resp)
                                
                                # Mapear respuesta al resultado
                                resultado['Estado'] = 'OK'
                                for field in schema_list:
                                    key = field.get('label', field.get('name'))
                                    # Buscamos la key en el JSON de respuesta. 
                                    # Intentamos ser flexibles (exact match o lowercase)
                                    val = datos.get(key)
                                    if val is None:
                                        # Fallback search case insensitive
                                        for k_json, v_json in datos.items():
                                            if k_json.lower() == key.lower():
                                                val = v_json
                                                break
                                    
                                    resultado[key] = val if val is not None else 'No encontrado'
                                    
                            except json.JSONDecodeError:
                                resultado['Estado'] = "Error JSON Gemini"
                        else:
                             resultado['Estado'] = "Respuesta vacía"

                    except Exception as e:
                        # Fallback for 404/Model errors -> Try pro model or report specific error
                        err_msg = str(e)
                        if "404" in err_msg and "models/" in err_msg:
                            resultado['Estado'] = "Error Modelo (404): Verifica modelo en app.py"
                        else:
                            resultado['Estado'] = f"Error Gemini: {err_msg}"
                else:
                    resultado['Estado'] = f"Error Web {resp.status}"
                    
        except Exception as e:
            resultado['Estado'] = f"Error Conexión: {str(e)}"
            
        return resultado

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files: return 'Falta el archivo'
        file = request.files['file']
        
        # 1. Leer Esquema Dinámico del Formulario
        custom_schema_json = request.form.get('custom_schema')
        schema_list = DEFAULT_SCHEMA
        
        if custom_schema_json:
            try:
                schema_list = json.loads(custom_schema_json)
                # Validar estructura básica
                if not isinstance(schema_list, list): raise ValueError("Format error")
            except Exception as e:
                print(f"Error parsing schema: {e}")
                schema_list = DEFAULT_SCHEMA

        if file.filename == '': return 'Nombre vacío'

        if file:
            try:
                # Leer Excel
                df = pd.read_excel(file, engine='openpyxl')
                # Normalización de columnas
                df.columns = [c.strip() for c in df.columns]
                
                # Buscar url_image
                col_url = None
                for c in df.columns:
                    if c.lower() == 'url_image':
                        col_url = c
                        break
                
                if not col_url:
                     return f"Error: Falta columna 'url_image'. Columnas detectadas: {list(df.columns)}"

                # Función generadora para Stream
                def generate_csv():
                    si = io.StringIO()
                    writer = csv.writer(si)
                    
                    # 2. Cabeceras Dinámicas
                    # Fijas + Las definidas en el esquema
                    dynamic_headers = [f['label'] for f in schema_list]
                    headers = ['ID Orden', 'URL', 'Estado'] + dynamic_headers
                    
                    # Escribir BOM para que Excel abra UTF-8 correctamente
                    si.write('\ufeff')
                    writer.writerow(headers)
                    yield si.getvalue()
                    si.seek(0); si.truncate(0)

                    async def run_processing():
                        semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
                        connector = aiohttp.TCPConnector(limit=100)
                        async with aiohttp.ClientSession(connector=connector) as session:
                            records = df.to_dict('records')
                            tasks = []
                            
                            for row in records:
                                tasks.append(asyncio.create_task(
                                    process_single_row(session, row, col_url, semaphore, schema_list)
                                ))
                            
                            for task in asyncio.as_completed(tasks):
                                result = await task
                                
                                # Construir fila de salida dinámica
                                output_row = [
                                    result.get('ID Orden', ''), 
                                    result.get('URL', ''), 
                                    result.get('Estado', '')
                                ]
                                # Agregar valores dinámicos en orden
                                for field in schema_list:
                                    key = field['label']
                                    output_row.append(result.get(key, ''))
                                    
                                writer.writerow(output_row)
                                yield si.getvalue()
                                si.seek(0); si.truncate(0)

                    # Loop Flask
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    try:
                        iter_gen = run_processing().__aiter__()
                        while True:
                            try:
                                chunk = loop.run_until_complete(iter_gen.__anext__())
                                yield chunk
                            except StopAsyncIteration:
                                break
                    finally:
                        loop.close()

                return Response(
                    stream_with_context(generate_csv()),
                    mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=salida_visionAI_{int(time.time())}.csv"}
                )

            except Exception as e:
                import traceback
                traceback.print_exc()
                return f"🔥 Error crítico: {str(e)}"

    return render_template('index.html')

if __name__ == '__main__':
    print(f"🚀 Servidor GEMINI Optimizada (Async) iniciado")
    print(f"   - MAX_CONCURRENCY: {MAX_CONCURRENCY}")
    if not GOOGLE_API_KEY:
        print("   - ⚠️  Falta GOOGLE_API_KEY")
    app.run(debug=True, port=5000)