import os
import json
from src.schemas import CustomerPreferences

MODEL_NAME = os.getenv('OLLAMA_MODEL', 'qwen2.5:3b')
INTENT_SYSTEM_PROMPT = '''Extract the customer's current fragrance preferences from the full conversation. Return all JSON fields, using English catalog labels for characters and seasons. Use null or [] only when information is unknown. Latest explicit corrections override older preferences. Never treat assistant suggestions as customer preferences. Never invent fragrance names. Strict exclusions only when explicitly forbidden; not too sweet is not a strict exclusion. Translate fruity=fruité, fresh=frais, sweet=sucré, summer=été. semantic_query summarizes positive olfactory preferences and soft nuances; omit strict exclusions from this query because they are filtered separately. Ask one French clarification question if no meaningful olfactory direction is known, otherwise null. product_type and target are short French labels with a capital letter (Bougie, Brume corporelle, Gel douche; Sportifs). emotional_universe holds short French evocations (vacances, bord de mer, élégance). desired_notes holds only ingredients the customer explicitly named, in French; [] if none. intensity is subtle, moderate or intense only if the customer stated it (pas trop fort = subtle), otherwise null; soft or elegant does not imply an intensity. Example customer: Je veux une brume fruitée et fraîche pour jeunes femmes, pour l'été, sans aucune note sucrée, pas trop forte. Output: {"product_type":"Brume corporelle","target":"Jeunes femmes","desired_characters":["fruity","fresh"],"desired_seasons":["summer"],"excluded_characters":["sweet"],"emotional_universe":[],"semantic_query":"Brume fruitée et fraîche pour les jeunes femmes en été","clarification_question":null,"intensity":"subtle","desired_notes":[]}.'''

OLLAMA_HOST = 'http://127.0.0.1:11434'

# Grounding: a small model (3B) copies the prompt example or over-interprets ("élégante" → earthy).
# A structured field is kept only if the customer's own words support it; interpretations stay in
# semantic_query, which feeds the semantic search. French and English stems, accents removed.
CHARACTER_STEMS = {
    'floral': ['flor', 'fleur', 'rose', 'jasmin', 'muguet', 'pivoine'], 'warm': ['chaud', 'chaleur', 'warm'],
    'citrusy': ['agrum', 'citr', 'hesper', 'bergamot', 'orange', 'pamplemousse', 'mandarin'],
    'fresh': ['frais', 'fraich', 'fresh'], 'sweet': ['sucr', 'gourmand', 'sweet', 'vanill', 'caramel'],
    'spicy': ['epic', 'spic', 'cannelle', 'poivr'], 'woody': ['bois', 'wood', 'cedre', 'santal'],
    'fruity': ['fruit', 'peche', 'fraise', 'framboise', 'pomme', 'poire', 'mangue', 'cassis'],
    'earthy': ['terre', 'terreu', 'earth', 'mousse'], 'creamy': ['crem', 'cream', 'lact'],
    'herbal': ['herb', 'aromat', 'lavande', 'menthe'], 'powdery': ['poudr', 'powder'],
    'resinous': ['resin', 'encens'], 'musky': ['musc', 'musk'], 'green': ['vert', 'green', 'feuill'],
    'amber': ['ambr', 'amber'], 'smoky': ['fum', 'smok'], 'clean': ['propre', 'clean', 'savon', 'linge'],
    'salty': ['sale', 'salt', 'marin', 'iod', 'ocean', 'mer '], 'leathery': ['cuir', 'leather'], 'rich': ['riche', 'rich'],
}
SEASON_STEMS = {'spring': ['printemps', 'spring'], 'summer': ['ete', 'estiv', 'summer'],
                'autumn': ['automne', 'autumn', 'fall'], 'winter': ['hiver', 'hivern', 'noel', 'winter']}
# Words before a mention, in the same clause: a negation makes it a refusal, a softener a nuance.
NEGATIONS = (' pas ', ' sans ', ' aucun', ' ni ', ' jamais ', ' evit', ' surtout pas ')
SOFTENERS = (' trop ', ' peu ', ' legerement ', ' moins ', ' pas tres ')


def _norm(text: str) -> str:
    import unicodedata
    text = unicodedata.normalize('NFKD', text.lower())
    return ' ' + ''.join(c for c in text if not unicodedata.combining(c)) + ' '


def _stem_positions(text: str, stems: list[str]) -> list[int]:
    import re
    return [m.start() for stem in stems for m in re.finditer(r'(?<![a-z])' + re.escape(stem), text)]


def _clause_before(text: str, i: int) -> str:
    """Words before position i, back to the start of the clause (max ~40 chars)."""
    import re
    before = text[max(0, i - 40):i]
    return ' ' + re.split(r'[.,;:!?]', before)[-1]


def _mention_kind(text: str, i: int) -> str:
    before = _clause_before(text, i)
    if any(s in before for s in SOFTENERS):
        return 'nuance'    # "pas d'un parfum trop sucré", "peu sucré"
    if any(n in before for n in NEGATIONS):
        return 'refusal'   # "sans aucune note sucrée", "surtout pas de vanille"
    return 'wish'


def ground(p: CustomerPreferences, user_text: str) -> CustomerPreferences:
    text = _norm(user_text)
    kinds = lambda stems: {_mention_kind(text, i) for i in _stem_positions(text, stems)}
    # wanted only if mentioned at least once outside a negation or a nuance
    p.desired_characters = [c for c in p.desired_characters if 'wish' in kinds(CHARACTER_STEMS[c])]
    p.desired_seasons = [s for s in p.desired_seasons if kinds(SEASON_STEMS[s])]
    # strict exclusion only for an explicit refusal; "pas trop sucré" is a nuance (project brief)
    p.excluded_characters = [c for c in p.excluded_characters if 'refusal' in kinds(CHARACTER_STEMS[c])]
    # nuances come from the text itself: only nuanced mentions, never wished nor refused elsewhere
    p.softened_characters = [c for c, stems in CHARACTER_STEMS.items()
                             if kinds(stems) == {'nuance'} and c not in p.excluded_characters]
    # named ingredients only: "fruité" or "fresh" are characters, not notes
    families = ('fruit', 'frais', 'fraic', 'fresh', 'flor', 'fleur', 'sucr', 'sweet', 'bois', 'wood', 'epic', 'spic',
                'agrum', 'citr', 'poudr', 'powder', 'musc', 'musk', 'vert', 'green', 'gourmand', 'chaud', 'warm')
    p.desired_notes = [n for n in p.desired_notes if n.strip() and _norm(n).strip()[:5] in text
                       and not _norm(n).strip().startswith(families)]
    said = lambda label: any(w in text for w in (w.rstrip('s') for w in _norm(label).split() if len(w) >= 4))
    # the prompt example ("Brume corporelle") must not become the product
    if p.product_type and not said(p.product_type):
        p.product_type = None
    # a target is people: not an evocation ("Vacances") nor an olfactory word
    universe = {_norm(u).strip() for u in p.emotional_universe}
    olfactory = [s for stems in (*CHARACTER_STEMS.values(), *SEASON_STEMS.values()) for s in stems]
    if p.target and (not said(p.target) or _norm(p.target).strip() in universe
                     or _stem_positions(_norm(p.target), olfactory)):
        p.target = None
    return p


def _llm_schema():
    # Every field required in the LLM output, even those with a Python default.
    schema = CustomerPreferences.model_json_schema()
    schema['properties'].pop('softened_characters')  # computed by ground(), not by the LLM
    schema['required'] = list(schema['properties'])
    return schema

def extract_preferences(messages: list[dict]) -> CustomerPreferences:
    import ollama
    client = ollama.Client(host=OLLAMA_HOST, timeout=120)
    response = client.chat(model=MODEL_NAME, messages=[{'role':'system','content':INTENT_SYSTEM_PROMPT}, {'role':'user','content':json.dumps(messages, ensure_ascii=False)}], format=_llm_schema(), options={'temperature':0})
    preferences = CustomerPreferences.model_validate_json(response.message.content)
    preferences = ground(preferences, ' '.join(m['content'] for m in messages if m.get('role') == 'user'))
    if set(preferences.desired_characters) & set(preferences.excluded_characters):
        preferences.clarification_question = 'Pouvez-vous préciser les notes que vous souhaitez conserver ou exclure ?'
    return preferences
