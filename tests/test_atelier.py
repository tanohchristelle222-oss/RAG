import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.main import app
from src.schemas import CustomerPreferences


def prefs(**kw):
    base = dict(product_type=None, target=None, desired_characters=[], desired_seasons=[], excluded_characters=[],
                emotional_universe=[], semantic_query='', clarification_question=None)
    return CustomerPreferences(**{**base, **kw})


FULL = prefs(product_type='Bougie', target='Femmes', desired_characters=['fruity'], desired_seasons=['summer'],
             emotional_universe=['élégance'], semantic_query="Bougie d'été fruitée et élégante", intensity='moderate')


class AtelierTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def turn(self, state=None, user_input=None, extracted=None):
        with patch('src.atelier.extract_preferences', return_value=extracted) as mock:
            r = self.client.post('/atelier/chat', json={'projectState': state or {}, 'userInput': user_input})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json(), mock

    def test_greeting_has_no_guidance(self):
        body, _ = self.turn(state={'firstName': 'Christelle'})
        self.assertIn('Christelle', body['message'])
        self.assertNotIn('chips', body)
        self.assertNotIn('entry', body)

    def test_asks_missing_info_once_then_recommends(self):
        partial = prefs(product_type='Bougie', desired_characters=['fruity'], desired_seasons=['summer'],
                        semantic_query="Bougie d'été fruitée")
        body, _ = self.turn({'step': 'product'}, {'type': 'text', 'text': "Je veux une bougie d'été fruitée"}, partial)
        self.assertEqual(body['projectUpdates']['product'], 'Bougie')
        self.assertIn('Fruité', body['projectUpdates']['ambiance'])
        self.assertEqual(body['projectUpdates']['aiAsked'], ['target'])
        self.assertIn('Femmes', body['chips'])
        # same brief, target already asked: next missing question is intensity
        body, _ = self.turn({'step': body['step'], 'aiAsked': ['target']}, {'type': 'chips', 'values': ['Mixte']}, partial)
        self.assertEqual(body['projectUpdates']['aiAsked'], ['target', 'intensity'])
        # everything asked once: recommendations, even if the client skipped answers
        body, _ = self.turn({'step': body['step'], 'aiAsked': ['target', 'intensity']}, {'type': 'text', 'text': 'peu importe'}, partial)
        self.assertEqual(body['step'], 'reveal')
        self.assertEqual(len(body['blends']), 3)
        blend = body['blends'][0]
        for key in ('id', 'name', 'family', 'top', 'heart', 'base', 'tags'):
            self.assertTrue(blend[key], key)

    def test_history_is_sent_to_llm(self):
        history = [{'input': {'type': 'text', 'text': 'Une bougie'}, 'reply': 'Quelle *ambiance* ?'}]
        _, mock = self.turn({'step': 'ambiance', 'history': history}, {'type': 'chips', 'values': ['Fruité', 'Frais']}, FULL)
        messages = mock.call_args.args[0]
        self.assertEqual(messages, [{'role': 'user', 'content': 'Une bougie'},
                                    {'role': 'assistant', 'content': 'Quelle ambiance ?'},
                                    {'role': 'user', 'content': 'Fruité, Frais'}])

    def test_complete_brief_recommends_directly(self):
        body, _ = self.turn({'step': 'product'}, {'type': 'text', 'text': 'tout'}, FULL)
        self.assertEqual(body['step'], 'reveal')
        self.assertEqual(body['projectUpdates']['intensity'], 'Modérée')

    def test_excluded_notes_never_recommended(self):
        brief = FULL.model_copy(update={'excluded_characters': ['sweet']})
        body, _ = self.turn({'step': 'product'}, {'type': 'text', 'text': 'sans sucré'}, brief)
        self.assertIn('Sans sucré', body['projectUpdates']['constraints'])
        self.assertTrue(all('Sucré' not in b['tags'].split(' · ') for b in body['blends']))

    def test_sample_and_expert_actions(self):
        state = {'step': 'reveal', 'blends': [{'id': 'b1', 'name': 'B1'}], 'projectName': 'Bougie été'}
        body, mock = self.turn(state, {'type': 'action', 'action': 'sample', 'blendId': 'b1', 'orderNumber': 'GA-1'})
        mock.assert_not_called()
        self.assertEqual(body['step'], 'done')
        self.assertEqual(body['confirmation']['number'], 'GA-1')
        body, _ = self.turn(state, {'type': 'action', 'action': 'expert', 'blendId': None})
        self.assertEqual(body['projectUpdates']['status'], 'expert')

    def test_llm_failure_lets_site_fall_back(self):
        with patch('src.atelier.extract_preferences', side_effect=ConnectionError):
            r = self.client.post('/atelier/chat', json={'projectState': {}, 'userInput': {'type': 'text', 'text': 'x'}})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.json()['detail']['code'], 'ollama_unavailable')

    def test_cors_for_site(self):
        r = self.client.options('/atelier/chat', headers={'Origin': 'http://localhost:5500',
                                                         'Access-Control-Request-Method': 'POST'})
        self.assertEqual(r.headers.get('access-control-allow-origin'), 'http://localhost:5500')


class SoftConstraintRankingTest(unittest.TestCase):
    def setUp(self):
        from src.recommandation import load_catalog
        self.rows, self.vectors, _ = load_catalog()

    def top(self, brief, k=20):
        from src.recommandation import recommend
        return recommend(brief, top_k=k, query_vector=self.vectors[0])

    def test_nuance_pushes_down_without_removing(self):
        brief = prefs(desired_characters=['fruity'], semantic_query='q')
        sweet_before = sum('sweet' in r.character for r in self.top(brief))
        sweet_after = sum('sweet' in r.character for r in self.top(brief.model_copy(update={'softened_characters': ['sweet']})))
        self.assertLess(sweet_after, sweet_before)
        everything = self.top(brief.model_copy(update={'softened_characters': ['sweet']}), k=len(self.rows))
        self.assertTrue(any('sweet' in r.character for r in everything))  # pushed down, not filtered

    def test_target_gender(self):
        from src.recommandation import fragrance_gender, target_gender
        self.assertEqual(target_gender('Femmes'), 'f')
        self.assertEqual(target_gender('Jeunes hommes'), 'm')
        self.assertIsNone(target_gender('Mixte'))
        by_name = {r['name']: r for r in self.rows}
        self.assertEqual(fragrance_gender(by_name["L'Homme Prada"]), 'm')
        self.assertEqual(fragrance_gender(by_name['For Her']), 'f')
        brief = prefs(desired_characters=['fruity'], semantic_query='q', target='Femmes')
        self.assertFalse([r.name for r in self.top(brief, k=10) if fragrance_gender(by_name[r.name]) == 'm'])


class GroundingTest(unittest.TestCase):
    def check(self, text, desired, excluded):
        from src.intent import ground
        p = prefs(desired_characters=['fruity', 'sweet', 'woody'], excluded_characters=['sweet', 'woody'])
        g = ground(p, text)
        self.assertEqual((g.desired_characters, g.excluded_characters), (desired, excluded), text)

    def test_nuance_is_neither_wish_nor_exclusion(self):
        # the project brief's own example
        self.check("Une odeur fruitée, douce et élégante. Je ne veux pas d'un parfum trop sucré.", ['fruity'], [])
        self.check('Peu sucré, et pas de bois', [], ['woody'])

    def test_product_and_target_must_be_said(self):
        from src.intent import ground
        text = "Quelque chose qui rappelle les vacances d'été, fruité"
        g = ground(prefs(product_type='Brume corporelle', target='Vacances', emotional_universe=['vacances']), text)
        self.assertEqual((g.product_type, g.target), (None, None))
        g = ground(prefs(product_type='Bougie', target='Femmes'), 'Une bougie pour les femmes')
        self.assertEqual((g.product_type, g.target), ('Bougie', 'Femmes'))

    def test_nuance_is_recorded(self):
        from src.intent import ground
        g = ground(prefs(), "Fruité, je ne veux pas d'un parfum trop sucré")
        self.assertEqual(g.softened_characters, ['sweet'])
        g = ground(prefs(), "Pas trop sucré... finalement une note sucrée me va")
        self.assertEqual(g.softened_characters, [])

    def test_explicit_refusal_is_strict(self):
        self.check('Une brume fruitée, sans aucune note sucrée', ['fruity'], ['sweet'])
        self.check('Un parfum sucré et gourmand, surtout pas boisé', ['sweet'], ['woody'])


if __name__ == '__main__':
    unittest.main()
