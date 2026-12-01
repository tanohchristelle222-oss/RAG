from threading import RLock
from src.schemas import ChatRequest, ChatResponse
from src.intent import extract_preferences
from src.recommandation import recommend

CAVEAT = 'La compatibilité avec votre produit et les contraintes de formulation restent à vérifier.'
FULL_MESSAGE = f'Voici des pistes olfactives issues du catalogue de démonstration. {CAVEAT}'
PARTIAL_MESSAGE = ("Nous avons sélectionné les fragrances qui se rapprochent le plus de votre univers olfactif. "
                   "Elles ne répondent pas entièrement à vos préférences, mais peuvent constituer un point de départ. "
                   f"{CAVEAT} Vous souhaitez une sélection plus personnalisée ? Nous pouvons transmettre votre demande à un expert Givaudan.")
NO_RESULT_MESSAGE = ('Aucune référence ne satisfait les filtres du catalogue. Souhaitez-vous assouplir certains critères, '
                     'ou que nous transmettions votre demande à un expert Givaudan ?')

_sessions = {}
_lock = RLock()

def handle_chat(request: ChatRequest) -> ChatResponse:
    # Single-process demo: serialize turns to preserve conversation order.
    with _lock:
        history = _sessions.get(request.session_id, []) + [{'role':'user','content':request.message}]
        preferences = extract_preferences(history)
        question = preferences.clarification_question
        if not preferences.semantic_query.strip() or not (preferences.desired_characters or preferences.emotional_universe or preferences.desired_seasons):
            question = question or 'Quel univers olfactif recherchez-vous : fruité, floral, frais, boisé ou autre ?'
        if question:
            result = ChatResponse(session_id=request.session_id, message=question, status='clarification_needed')
        else:
            items = recommend(preferences)
            if not items:
                result = ChatResponse(session_id=request.session_id, message=NO_RESULT_MESSAGE, status='clarification_needed', expert_contact_suggested=True)
            elif all(item.partial_match for item in items):
                result = ChatResponse(session_id=request.session_id, message=PARTIAL_MESSAGE, status='recommendations_ready', recommendations=items, partial_match=True, expert_contact_suggested=True)
            else:
                result = ChatResponse(session_id=request.session_id, message=FULL_MESSAGE, status='recommendations_ready', recommendations=items)
        _sessions[request.session_id] = (history + [{'role':'assistant','content':result.message}])[-20:]
        return result
