import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from src.main import app
from src.schemas import CustomerPreferences, FragranceRecommendation
from src.recommandation import recommend, load_catalog, MIN_CRITERIA_COVERAGE

class BackendTest(unittest.TestCase):
    def test_catalog_and_chat(self):
        rows, vectors, _ = load_catalog()
        self.assertEqual(len(rows), 1479)
        p = CustomerPreferences(product_type='body_mist',target=None,desired_characters=['fruity','fresh'],desired_seasons=['summer'],excluded_characters=['sweet'],emotional_universe=[],semantic_query='fruity fresh',clarification_question=None)
        items = recommend(p, query_vector=vectors[0])
        self.assertEqual(len(items),5)
        self.assertTrue(all('sweet' not in r.character for r in items))
        with patch('src.chat.extract_preferences',return_value=p), patch('src.chat.recommend',return_value=items):
            response=TestClient(app).post('/api/chat',json={'session_id':'test','message':'fruité frais sans sucre'})
            self.assertEqual(response.status_code,200)
            self.assertEqual(len(response.json()['recommendations']),5)
        p.clarification_question='Quel univers ?'
        with patch('src.chat.extract_preferences',return_value=p):
            response=TestClient(app).post('/api/chat',json={'session_id':'test2','message':'bonjour'})
            self.assertEqual(response.json()['status'],'clarification_needed')

    def test_coverage_threshold(self):
        rows, vectors, _ = load_catalog()
        base = dict(product_type=None,target=None,excluded_characters=[],emotional_universe=[],semantic_query='q',clarification_question=None)
        # Unreachable combination: no fragrance has all these tags, so every result is partial.
        hard = CustomerPreferences(desired_characters=['leathery','salty','smoky','herbal','powdery','fruity'],desired_seasons=['winter'],**base)
        items = recommend(hard, query_vector=vectors[0])
        self.assertTrue(items and all(r.partial_match and r.criteria_coverage < MIN_CRITERIA_COVERAGE for r in items))
        easy = CustomerPreferences(desired_characters=['fresh'],desired_seasons=['summer'],**base)
        self.assertTrue(any(not r.partial_match and r.criteria_coverage == 1 for r in recommend(easy, query_vector=vectors[0])))
        none = CustomerPreferences(desired_characters=[],desired_seasons=[],**base)
        self.assertTrue(all(r.criteria_coverage is None and not r.partial_match for r in recommend(none, query_vector=vectors[0])))

    def test_chat_partial_and_empty(self):
        p = CustomerPreferences(product_type=None,target=None,desired_characters=['fruity'],desired_seasons=[],excluded_characters=[],emotional_universe=[],semantic_query='fruity',clarification_question=None)
        item = FragranceRecommendation(id='x',name='X',house='H',description='d',character=['woody'],score=0.5,criteria_coverage=0.0,partial_match=True)
        client = TestClient(app)
        with patch('src.chat.extract_preferences',return_value=p), patch('src.chat.recommend',return_value=[item]):
            body = client.post('/api/chat',json={'session_id':'partial','message':'fruité'}).json()
        self.assertEqual(body['status'],'recommendations_ready')
        self.assertTrue(body['partial_match'] and body['expert_contact_suggested'])
        self.assertIn('expert', body['message'])
        with patch('src.chat.extract_preferences',return_value=p), patch('src.chat.recommend',return_value=[]):
            body = client.post('/api/chat',json={'session_id':'empty','message':'fruité'}).json()
        self.assertEqual(body['status'],'clarification_needed')
        self.assertTrue(body['expert_contact_suggested'])

if __name__ == '__main__': unittest.main()
