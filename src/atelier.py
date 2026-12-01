"""Adapter between the Givaudan Atelier site (designGivaudan) and this engine.

The site sends one turn at a time: {projectState, userInput, context} and expects
the same turn shape as its js/assistant.js engine:
{message, step, projectUpdates, changed, chips?, multiple?, placeholder?, blends?,
 noMatch?, confirmation?}.

Conversation: the client first describes the project freely (no guidance). The LLM
turns the whole conversation into a structured brief; Python then asks, one at a
time, for what is still missing (product, olfactory direction, target, intensity),
each question at most once, and finally recommends. The LLM never picks fragrances.
"""
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict

from src.intent import extract_preferences
from src.recommandation import load_catalog, recommend
from src.schemas import CustomerPreferences

CHARACTER_FR = {
    'floral': 'Floral', 'warm': 'Chaud', 'citrusy': 'Hespéridé', 'fresh': 'Frais', 'sweet': 'Sucré',
    'spicy': 'Épicé', 'woody': 'Boisé', 'fruity': 'Fruité', 'earthy': 'Terreux', 'creamy': 'Crémeux',
    'herbal': 'Herbacé', 'powdery': 'Poudré', 'resinous': 'Résineux', 'musky': 'Musqué', 'green': 'Vert',
    'amber': 'Ambré', 'smoky': 'Fumé', 'clean': 'Propre', 'salty': 'Salé', 'leathery': 'Cuiré', 'rich': 'Riche',
}
SEASON_FR = {'spring': 'Printemps', 'summer': 'Été', 'autumn': 'Automne', 'winter': 'Hiver'}
INTENSITY_FR = {'subtle': 'Subtile', 'moderate': 'Modérée', 'intense': 'Intense'}

TOP_K = 3
CAVEAT = 'La compatibilité avec votre produit et les contraintes de formulation restent à vérifier par nos parfumeurs.'

# Missing-information questions, asked in this order, each at most once.
# step: the site's step name (drives the progress bar "Votre projet / Vos envies").
QUESTIONS = [
    ('product', 'product', lambda p: not p.product_type,
     'Quel produit souhaitez-vous parfumer ?',
     ['Parfum fin', 'Soin du corps', 'Bain & douche', 'Bougie', 'Maison', 'Linge'], False,
     'Ex. : Une bougie parfumée pour le salon.'),
    ('direction', 'ambiance', lambda p: not (p.desired_characters or p.emotional_universe),
     'Quelle ambiance olfactive imaginez-vous ? Vous pouvez aussi décrire ce que vous voulez faire ressentir.',
     ['Fruité', 'Floral', 'Frais', 'Boisé', 'Gourmand', 'Épicé'], True,
     'Ex. : Quelque chose de lumineux qui rappelle les vacances.'),
    ('target', 'ambiance', lambda p: not p.target,
     'À qui s\'adresse ce produit ?',
     ['Femmes', 'Hommes', 'Mixte', 'Jeunes adultes', 'Famille'], False,
     'Ex. : Des femmes actives de 25 à 40 ans.'),
    ('intensity', 'intensity', lambda p: not p.intensity,
     'Quelle intensité recherchez-vous ?',
     ['Subtile', 'Modérée', 'Intense'], False,
     'Ex. : Discrète, pas trop entêtante.'),
]

# Short acknowledgment before each question: the first follows the client's description,
# the next ones vary so the exchange does not sound mechanical.
ACKS = ['Belle idée !', 'Noté.', 'Parfait.', 'Très bien.']

GREETING_PLACEHOLDER ="Ex. : Je veux créer une bougie d'été, fruitée et élégante."


class Open(BaseModel):
    model_config = ConfigDict(extra='allow')


class ProjectState(Open):
    step: Optional[str] = None
    firstName: Optional[str] = None
    product: Optional[str] = None
    projectName: Optional[str] = None
    blends: list[dict] = []
    aiAsked: list[str] = []
    history: list[dict] = []


class UserInput(Open):
    type: Literal['chips', 'groups', 'text', 'action']
    values: Optional[Any] = None
    text: Optional[str] = None
    action: Optional[str] = None
    blendId: Optional[str] = None
    orderNumber: Optional[str] = None
    format: Optional[str] = None
    name: Optional[str] = None
    address: Optional[str] = None


class AtelierChatRequest(BaseModel):
    projectState: ProjectState = ProjectState()
    userInput: Optional[UserInput] = None
    context: dict = {}


def input_text(inp: dict | None) -> str:
    """Text of one user input: typed text, or the chips picked."""
    if not inp:
        return ''
    if inp.get('text'):
        return str(inp['text']).strip()
    values = inp.get('values')
    if isinstance(values, list):
        return ', '.join(str(v) for v in values)
    if isinstance(values, dict):
        return ', '.join(str(v) for v in values.values() if v)
    return ''


def conversation(state: ProjectState, new_text: str) -> list[dict]:
    """The site's transcript [{input, reply}] + the new message, as chat messages."""
    messages = []
    for entry in state.history:
        text = input_text(entry.get('input'))
        if text:
            messages.append({'role': 'user', 'content': text})
        if entry.get('reply'):
            messages.append({'role': 'assistant', 'content': str(entry['reply']).replace('*', '')})
    messages.append({'role': 'user', 'content': new_text})
    return messages


def brief_fields(p: CustomerPreferences) -> dict:
    """Structured brief → the site's project card fields (French labels)."""
    ambiance = [CHARACTER_FR[c] for c in p.desired_characters]
    ambiance += [SEASON_FR[s] for s in p.desired_seasons]
    ambiance += [u.strip().capitalize() for u in p.emotional_universe if u.strip()]
    return {
        'product': p.product_type or None,
        'target': p.target or None,
        'ambiance': list(dict.fromkeys(ambiance)),
        'notes': [n.strip().capitalize() for n in p.desired_notes if n.strip()],
        'constraints': [f'Sans {CHARACTER_FR[c].lower()}' for c in p.excluded_characters]
                       + [f'Peu {CHARACTER_FR[c].lower()}' for c in p.softened_characters],
        'intensity': INTENSITY_FR.get(p.intensity) if p.intensity else None,
    }


def changed_fields(state: ProjectState, fields: dict) -> list[str]:
    current = state.model_dump()
    return [k for k, v in fields.items() if v and v != current.get(k)]


def to_blend(rec) -> dict:
    """Catalogue recommendation → the site's blend card."""
    rows, _, _ = load_catalog()
    row = next(r for r in rows if r['id'] == rec.id)
    join = lambda notes: ', '.join(notes[:4]) or '—'
    coverage = rec.criteria_coverage
    match = None
    if coverage is not None:
        match = 'Correspond à vos critères' if not rec.partial_match else f'Correspondance partielle ({round(coverage * 100)} %)'
    tags = [CHARACTER_FR.get(c, c) for c in row['character']] + [SEASON_FR.get(s, s) for s in row.get('seasons', [])]
    return {
        'id': row['id'],
        'name': row['name'],
        'family': f"{row.get('family') or 'Fragrance'} · {row['house']}",
        'top': join(row.get('top_notes') or []),
        'heart': join(row.get('heart_notes') or []),
        'base': join(row.get('base_notes') or []),
        'tags': ' · '.join(dict.fromkeys(tags)),
        'match': match,
        'description': row.get('description'),
        'criteriaCoverage': coverage,
        'partialMatch': rec.partial_match,
    }


def reveal(prefs: CustomerPreferences, fields: dict, changed: list[str], asked: list[str]) -> dict:
    items = recommend(prefs, top_k=TOP_K)
    blends = [to_blend(r) for r in items]
    updates = {**fields, 'aiAsked': asked, 'blends': blends}
    if not blends:
        return {'message': "Aucune fragrance du catalogue ne respecte toutes vos exigences. "
                           "Vous pouvez assouplir certains critères, ou transmettre votre brief à un expert Givaudan.",
                'step': 'reveal', 'projectUpdates': updates, 'changed': changed, 'blends': [], 'noMatch': True,
                'placeholder': 'Ex. : Finalement, une touche sucrée me va.'}
    if all(r.partial_match for r in items):
        message = ("Voici les fragrances qui se rapprochent le plus de votre univers. Elles ne répondent pas "
                   f"entièrement à vos préférences, mais peuvent constituer un point de départ. {CAVEAT}")
    else:
        message = f"Merci, j'ai ce qu'il me faut. Voici {len(blends)} pistes olfactives sélectionnées pour votre projet. {CAVEAT}"
    return {'message': message, 'step': 'reveal', 'projectUpdates': updates, 'changed': changed,
            'blends': blends, 'placeholder': 'Vous pouvez affiner : « plus frais », « sans vanille »…'}


def greeting(state: ProjectState) -> dict:
    name = f' {state.firstName}' if state.firstName else ''
    return {'message': f"Bonjour{name}, quel plaisir de vous accueillir ! Quel projet parfumé avez-vous en tête ?",
            'step': 'product', 'projectUpdates': {'aiAsked': []}, 'placeholder': GREETING_PLACEHOLDER}


def action_turn(state: ProjectState, inp: UserInput) -> dict:
    blends = state.blends or []
    blend = next((b for b in blends if b.get('id') == inp.blendId), None)
    name = state.projectName or state.product or 'Mon projet'
    if inp.action == 'start_chat':
        return greeting(state)
    if inp.action == 'resume':
        return {'message': f'Bon retour. Voici où nous en étions pour votre projet *{name}*.', 'step': 'reveal',
                'projectUpdates': {}, 'recap': True, 'resume': True, 'blends': blends}
    if inp.action == 'expert':
        return {'message': 'Votre brief est transmis à un expert Givaudan, qui vous recontactera sous 48 h.',
                'step': 'done', 'projectUpdates': {'status': 'expert', 'blend': blend['id'] if blend else None,
                                                   'projectName': name}}
    if inp.action == 'sample':
        if not blends:
            return {'message': "Il n'y a pas encore de fragrance à échantillonner. Souhaitez-vous l'avis d'un expert ?",
                    'step': state.step, 'projectUpdates': {}, 'blends': [], 'noMatch': True}
        number = inp.orderNumber or 'GA-2026-0001'
        return {'message': 'Votre demande d\'échantillon est confirmée.', 'step': 'done',
                'projectUpdates': {'status': 'requested', 'blend': (blend or blends[0])['id'],
                                   'format': inp.format or 'Échantillon 50 ml',
                                   'projectName': (inp.name or '').strip() or name,
                                   'address': inp.address, 'orderNumber': number},
                'confirmation': {'number': number, 'delivery': 'Livraison estimée sous 5 jours ouvrés'}}
    if inp.action in ('edit_brief', 'edit_topic'):
        return {'message': 'Bien sûr. Dites-moi ce que vous souhaitez changer, avec vos mots.', 'step': 'ambiance',
                'projectUpdates': {}, 'placeholder': 'Ex. : Plus boisé, et pour l\'hiver.'}
    return {'message': 'Vous pouvez demander un échantillon, échanger avec un expert ou affiner votre demande.',
            'step': state.step, 'projectUpdates': {}}


def atelier_turn(req: AtelierChatRequest) -> dict:
    state, inp = req.projectState, req.userInput
    if inp is None:
        return greeting(state)
    if inp.type == 'action':
        return action_turn(state, inp)

    text = input_text(inp.model_dump())
    if not text:
        return {'message': 'Je n\'ai pas compris. Pouvez-vous décrire votre projet ?', 'step': state.step or 'product',
                'projectUpdates': {}}
    prefs = extract_preferences(conversation(state, text))
    fields = brief_fields(prefs)
    changed = changed_fields(state, fields)
    asked = list(state.aiAsked)

    # Same character both wished and refused (e.g. "fruité" then "sans fruit"): ask, precisely.
    conflict = [c for c in prefs.desired_characters if c in prefs.excluded_characters]
    if conflict:
        label = CHARACTER_FR[conflict[0]].lower()
        return {'message': f"Je veux être sûr de bien vous comprendre : souhaitez-vous une touche {label}, "
                           "ou préférez-vous l'éviter complètement ?",
                'step': state.step or 'ambiance', 'chips': [f'Une touche {label}', 'À éviter complètement'],
                'multiple': False, 'projectUpdates': {**fields, 'aiAsked': asked}, 'changed': changed}

    # After the first proposals, any message refines the brief and gets new proposals.
    if state.step not in ('reveal', 'done'):
        for key, step, missing, question, chips, multiple, placeholder in QUESTIONS:
            if key not in asked and missing(prefs):
                lead = (ACKS[len(asked) % len(ACKS)] if changed else "D'accord.") + ' '
                asked.append(key)
                return {'message': lead + question, 'step': step, 'chips': chips, 'multiple': multiple,
                        'placeholder': placeholder, 'projectUpdates': {**fields, 'aiAsked': asked}, 'changed': changed}

    # Nothing usable to search with, even after asking.
    if not prefs.semantic_query.strip() or not (prefs.desired_characters or prefs.emotional_universe or prefs.desired_seasons):
        return {'message': 'Pour vous proposer des fragrances, décrivez-moi au moins une ambiance ou une sensation recherchée.',
                'step': 'ambiance', 'projectUpdates': {**fields, 'aiAsked': asked}, 'changed': changed,
                'placeholder': QUESTIONS[1][6]}
    return reveal(prefs, fields, changed, asked)
