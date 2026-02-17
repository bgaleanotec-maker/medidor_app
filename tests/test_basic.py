import unittest
from app import app
import os

class BasicTests(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.app = app.test_client()

    def test_home_page(self):
        """Test that the home page loads correctly."""
        response = self.app.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Gemini', response.data) # Assuming 'Gemini' is in the template

    def test_post_no_file(self):
        """Test posting without a file."""
        response = self.app.post('/')
        self.assertIn(b'Falta el archivo', response.data)

if __name__ == '__main__':
    unittest.main()
