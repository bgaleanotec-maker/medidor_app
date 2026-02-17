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

app = Flask(__name__)

# --- CONFIGURACIÓN DE GOOGLE ---
# Nota: Si compartes este código, borra esta línea por seguridad.
GOOGLE_API_KEY = "AIzaSyA7W-EXpiFDh5wKC4J7YZ8Y06GkTiXYMkg"

try:
    genai.configure(api_key=GOOGLE_API_KEY)
except Exception as e:
    print(f"Error configurando API Key: {e}")

# Configuración del Modelo Gemini 1.5 Flash
generation_config = {
    "temperature": 0.0,
    "response_mime_type": "application/json",
}

model = genai.GenerativeModel(
    "gemini-1.5-flash",
    generation_config=generation_config,
    system_instruction="""Eres un experto en lectura de medidores de servicios públicos. 
    Tu misión es analizar la imagen y extraer los datos técnicos con precisión.
    Debes devolver un JSON con estos campos:
    - es_medidor: (true/false) ¿Es una foto de un medidor?
    - lectura: (string) Los números principales de la lectura. Si no es claro, pon 'ILEGIBLE'.
    - tipo: (string) 'Analogo', 'Digital' o 'Desconocido'.
    - marca: (string) Marca del medidor (ej. Schlumberger, Itron, etc) o 'N/A'.
    - anomalia: (string) Si ves algo roto, manipulado o borroso, descríbelo brevemente."""
)

# --- CONFIGURACIÓN DE CONCURRENCIA ---
# Ajusta este valor según tu cuota de API (Paid Tier puede manejar más, Free Tier ~2-15 RPM)
# Para "1 millón de registros", necesitas una cuota alta. 
# Si usas Free Tier, pon esto en 2 o 3 y añade retardos.
# Si tienes Paid Tier, puedes subirlo a 50-100.
MAX_CONCURRENCY = 5 

async def process_single_row(session, row, col_url, semaphore):
    """Procesa una sola fila: descarga imagen -> analiza con Gemini -> devuelve resultado"""
    async with semaphore:
        raw_url = str(row.get(col_url, '')).strip()
        orden = row.get('ord_id', 'N/A')
        
        # 1. Corregir URL
        if raw_url and not raw_url.startswith(('http://', 'https://')):
            url = 'https://' + raw_url
        else:
            url = raw_url

        resultado_base = {
            'ID Orden': orden,
            'URL': url,
            'Estado': 'Pendiente',
            '¿Es Medidor?': 'N/A',
            'Lectura IA': 'N/A',
            'Tipo': 'N/A',
            'Marca': 'N/A',
            'Observaciones': ''
        }

        if len(url) < 10:
            resultado_base['Estado'] = "URL Inválida"
            return resultado_base

        try:
            # 2. Descargar imagen (Async)
            async with session.get(url, timeout=20, ssl=False) as resp:
                if resp.status == 200:
                    image_bytes = await resp.read()
                    
                    # 3. Preguntar a Gemini (Async)
                    try:
                        # Nota: generate_content_async es la clave para no bloquear
                        response = await model.generate_content_async([
                            "Analiza esta imagen y extrae la lectura del medidor.",
                            {"mime_type": "image/jpeg", "data": image_bytes}
                        ])
                        
                        datos = json.loads(response.text)
                        
                        resultado_base.update({
                            'Estado': 'OK',
                            '¿Es Medidor?': datos.get('es_medidor'),
                            'Lectura IA': datos.get('lectura'),
                            'Tipo': datos.get('tipo'),
                            'Marca': datos.get('marca'),
                            'Observaciones': datos.get('anomalia')
                        })
                        
                    except Exception as e:
                        resultado_base['Estado'] = f"Error Gemini: {str(e)}"
                else:
                    resultado_base['Estado'] = f"Error Web {resp.status}"
                    
        except Exception as e:
            resultado_base['Estado'] = f"Error Conexión: {str(e)}"
            
        return resultado_base

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files: return 'Falta el archivo'
        file = request.files['file']
        if file.filename == '': return 'Nombre vacío'

        if file:
            # Leer Excel en memoria (pandas es rápido para esto, incluso con 1M filas usa ~100MB RAM)
            try:
                # Usamos engine='openpyxl' para .xlsx
                df = pd.read_excel(file, engine='openpyxl')
                col_url = 'url_image'
                
                if col_url not in df.columns:
                    return f"Error: El Excel debe tener la columna '{col_url}'"
                
                # Función generadora para Stream
                def generate_csv():
                    # Crear buffer en memoria para CSV
                    si = io.StringIO()
                    writer = csv.writer(si)
                    
                    # Escribir cabecera
                    headers = ['ID Orden', 'URL', 'Estado', '¿Es Medidor?', 'Lectura IA', 'Tipo', 'Marca', 'Observaciones']
                    writer.writerow(headers)
                    yield si.getvalue()
                    si.seek(0)
                    si.truncate(0)

                    # Bucle de eventos Asyncio
                    async def run_processing():
                        semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
                        async with aiohttp.ClientSession() as session:
                            # Procesamos en lotes o uno por uno, pero yielded inmediatamente
                            tasks = []
                            # Iterrows es lento, convertimos a dictrecords para velocidad
                            records = df.to_dict('records')
                            
                            # Opción ideal para stream: usar as_completed
                            pending = []
                            for row in records:
                                task = asyncio.create_task(process_single_row(session, row, col_url, semaphore))
                                pending.append(task)
                                
                                # Para no saturar memoria con 1 millon de tareas, limitamos las pendientes
                                if len(pending) >= MAX_CONCURRENCY * 2: 
                                    # Esperamos a que termine al menos una (o un lote)
                                    done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                                    pending = list(pending) # cast back to list
                                    
                                    for t in done:
                                        result = await t
                                        writer.writerow([
                                            result['ID Orden'], result['URL'], result['Estado'],
                                            result['¿Es Medidor?'], result['Lectura IA'], 
                                            result['Tipo'], result['Marca'], result['Observaciones']
                                        ])
                                        yield si.getvalue()
                                        si.seek(0)
                                        si.truncate(0)
                            
                            # Procesar restantes
                            if pending:
                                done, _ = await asyncio.wait(pending, return_when=asyncio.ALL_COMPLETED)
                                for t in done:
                                    result = await t
                                    writer.writerow([
                                        result['ID Orden'], result['URL'], result['Estado'],
                                        result['¿Es Medidor?'], result['Lectura IA'], 
                                        result['Tipo'], result['Marca'], result['Observaciones']
                                    ])
                                    yield si.getvalue()
                                    si.seek(0)
                                    si.truncate(0)

                    # Ejecutar el loop Async dentro del generador síncrono
                    # Flask necesita un generador síncrono, así que iteramos sobre el async generator
                    # Pero await dentro de yield no funciona directo en Flask normal sin Quart
                    # HACK: Usamos asyncio.run() no funciona si ya hay loop.
                    # HACK MEJORADO: iterar sobre los futures completados.

                    # Simplificación para Flask estándar (sin Quart):
                    # Usamos un loop nuevo en cada request (no ideal para prod high-scale, pero funciona aquí)
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    
                    # Ejecutamos el generador asíncrono
                    async_gen = run_processing()
                    
                    # Iterar manualmente el generador asíncrono
                    try:
                        iter_gen = async_gen.__aiter__()
                        while True:
                            try:
                                chunk = loop.run_until_complete(iter_gen.__anext__())
                                yield chunk
                            except StopAsyncIteration:
                                break
                    finally:
                        loop.close()

                # Retornar respuesta Streaming
                return Response(
                    stream_with_context(generate_csv()),
                    mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=Reporte_Gemini_{int(time.time())}.csv"}
                )

            except Exception as e:
                return f"🔥 Error crítico: {str(e)}"

    return render_template('index.html')

if __name__ == '__main__':
    print(f"🚀 Servidor GEMINI Optimizada (Async) iniciado en http://127.0.0.1:5000")
    app.run(debug=True, port=5000)