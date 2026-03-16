import re
from openai import NotGiven
from itertools import chain
import json
from client_env import http
import os

def get_user_context(account_cd):
    data = http.get(
        os.environ["FAPP_SERV_GIVER"] + "get_user_context/" + str(account_cd),
        
        headers = {
            "servercd": os.environ["SERVER_CODE"],
            "serverkey": os.environ["HELPER_SERVER_KEY"]
        },

        timeout = 60
    )
    data.raise_for_status()
    resp_elab = data.json()
    res = resp_elab["text"]
    return res

def get_user_jargon(account_cd):
    data = http.get(
        os.environ["FAPP_SERV_GIVER"] + "get_user_jargon/" + str(account_cd),
        
        headers = {
            "servercd": os.environ["SERVER_CODE"],
            "serverkey": os.environ["HELPER_SERVER_KEY"]
        },

        timeout = 60
    )
    data.raise_for_status()
    resp_elab = data.json()
    res = resp_elab["text"]
    
    return res

# Generic Whisper prompts in each language we support as explicitly selectable.
# This may improve transcription: https://cookbook.openai.com/examples/whisper_prompting_guide
# Beware: the PROMPT here is NOT used to provide INSTRUCTIONS, but rather STYLING and some minimum context
# (the thing you are transcribing is a meeting)
prompt_mapping = {
    "it": "Ciao, bentrovati in questo meeting... Un saluto a tutti i partecipanti, possiamo cominciare!",
    "en": "Hello, welcome to this meeting... Greetings to all participants, we can start!",
    "fr": "Bonjour, bienvenue à cette réunion... Salutations à tous les participants, nous pouvons commencer!",
    "de": "Hallo, willkommen zu diesem Meeting... Grüße an alle Teilnehmer, wir können beginnen!",
    "el": "Γεια σας, καλώς ήρθατε σε αυτήν τη συνάντηση... Χαιρετισμούς σε όλους τους συμμετέχοντες, μπορούμε να ξεκινήσουμε!",
    "hu": "Szia, üdvözöllek ebben a találkozón... Üdvözlet minden résztvevőnek, megkezdhetjük!",
    "sv": "Hej, välkomna till detta möte... Hälsningar till alla deltagare, vi kan börja!",
    "nl": "Hallo, welkom bij deze bijeenkomst... Groeten aan alle deelnemers, we kunnen beginnen!",
    "pl": "Cześć, witamy na tym spotkaniu... Pozdrowienia dla wszystkich uczestników, możemy zacząć!",
    "pt": "Olá, bem-vindos a esta reunião... Saudações a todos os participantes, podemos começar!",
    "ro": "Bună, bine ați venit la această întâlnire... Salutări tuturor participanților, putem începe!",
    "es": "Hola, bienvenidos a esta reunión... Saludos a todos los participantes, podemos comenzar!",
    "tr": "Merhaba, bu toplantıya hoş geldiniz... Tüm katılımcılara selamlar, başlayabiliriz!",
    "uk": "Привіт, ласкаво просимо на цю зустріч... Вітання всім учасникам, можемо почати!",
    "zh": "你好，欢迎参加这次会议... 向所有参会者问好，我们可以开始了。",
    "ru": "Привет, добро пожаловать на эту встречу... Приветствия всем участникам, мы можем начинать!",
    "ja": "こんにちは、この会議へようこそ！参加者の皆さんにご挨拶します、始めましょう。"
}

# List of hallucinatory sentences from Whisper (https://github.com/openai/whisper/discussions/928)
hallucination_mapping = {
    "en": [
        " www.mooji.org",
    ],
    "nl": [
        "Ondertitels ingediend door de Amara.org gemeenschap",
        "Ondertiteld door de Amara.org gemeenschap",
        "Ondertiteling door de Amara.org gemeenschap"
    ],
    "de": [
        "Untertitelung aufgrund der Amara.org-Community"
        "Untertitel im Auftrag des ZDF für funk, 2017",
        "Untertitel von Stephanie Geiges",
        "Untertitel der Amara.org-Community",
        "Untertitel im Auftrag des ZDF, 2017",
        "Untertitel im Auftrag des ZDF, 2020",
        "Untertitel im Auftrag des ZDF, 2018",
        "Untertitel im Auftrag des ZDF, 2021",
        "Untertitelung im Auftrag des ZDF, 2021",
        "Copyright WDR 2021",
        "Copyright WDR 2020",
        "Copyright WDR 2019",
        "SWR 2021",
        "SWR 2020",
    ],
    "fr": [
        "Sous-titres réalisés para la communauté d'Amara.org",
        "Sous-titres réalisés par la communauté d'Amara.org",
        "Sous-titres fait par Sous-titres par Amara.org",
        "Sous-titres réalisés par les SousTitres d'Amara.org",
        "Sous-titres par Amara.org",
        "Sous-titres par la communauté d'Amara.org",
        "Sous-titres réalisés pour la communauté d'Amara.org",
        "Sous-titres réalisés par la communauté de l'Amara.org",
        "Sous-Titres faits par la communauté d'Amara.org",
        "Sous-titres par l'Amara.org",
        "Sous-titres fait par la communauté d'Amara.org"
        "Sous-titrage ST' 501",
        "Sous-titrage ST'501",
        "Cliquez-vous sur les sous-titres et abonnez-vous à la chaîne d'Amara.org",
        "❤️ par SousTitreur.com",
    ],
    "it": [
        "Sottotitoli creati dalla comunità Amara.org",
        "Sottotitoli di Sottotitoli di Amara.org",
        "Sottotitoli e revisione al canale di Amara.org",
        "Sottotitoli e revisione a cura di Amara.org",
        "Sottotitoli e revisione a cura di QTSS",
        "Sottotitoli e revisione a cura di QTSS.",
        "Sottotitoli a cura di QTSS"
    ],
    "es": [
        "Subtítulos realizados por la comunidad de Amara.org",
        "Subtitulado por la comunidad de Amara.org",
        "Subtítulos por la comunidad de Amara.org",
        "Subtítulos creados por la comunidad de Amara.org",
        "Subtítulos en español de Amara.org",
        "Subtítulos hechos por la comunidad de Amara.org",
        "Subtitulos por la comunidad de Amara.org"
        "Más información www.alimmenta.com",
        "www.mooji.org",
    ],
    "gl": [
        "Subtítulos realizados por la comunidad de Amara.org"
    ],
    "pt": [
        "Legendas pela comunidade Amara.org",
        "Legendas pela comunidade de Amara.org",
        "Legendas pela comunidade do Amara.org",
        "Legendas pela comunidade das Amara.org",
        "Transcrição e Legendas pela comunidade de Amara.org"
    ],
    "la": [
        "Sottotitoli creati dalla comunità Amara.org",
        "Sous-titres réalisés para la communauté d'Amara.org"
    ],
    "ln": [
        "Sous-titres réalisés para la communauté d'Amara.org"
    ],
    "pl": [
        "Napisy stworzone przez społeczność Amara.org",
        "Napisy wykonane przez społeczność Amara.org",
        "Zdjęcia i napisy stworzone przez społeczność Amara.org",
        "napisy stworzone przez społeczność Amara.org",
        "Tłumaczenie i napisy stworzone przez społeczność Amara.org",
        "Napisy stworzone przez społeczności Amara.org",
        "Tłumaczenie stworzone przez społeczność Amara.org",
        "Napisy robione przez społeczność Amara.org"
        "www.multi-moto.eu",
    ],
    "ru": [
        "Редактор субтитров А.Синецкая Корректор А.Егорова"
    ],
    "tr": [
        "Yorumlarınızıza abone olmayı unutmayın.",
    ],
    "su": [
        "Sottotitoli creati dalla comunità Amara.org"
    ],
    "zh": [
        "字幕由Amara.org社区提供",
        "小編字幕由Amara.org社區提供"
    ]
}

def get_language_label(lang):
    lang_mapping = {
        "it": "Italian",
        "en": "English",
        "fr": "French",
        "de": "German",
        "el": "Greek",
        "hu": "Hungarian",
        "sv": "Swedish",
        "nl": "Dutch",
        "pl": "Polish",
        "pt": "Portuguese",
        "ro": "Romanian",
        "es": "Spanish",
        "tr": "Turkish",
        "uk": "English (UK)",
        "zh": "Chinese",
        "ru": "Russian",
        "ja": "Japanese"
    }
    return lang_mapping.get(lang, "")

def meeting_split_title(md):
    try:
        reg = re.compile(r"# ([^#\n]+)\n", re.MULTILINE)
        title = re.findall(reg, md)[0]
        text_fin = md.replace("# " + title, "")
    except:
        title = "Untitled meeting"
        text_fin = md

    if text_fin.startswith("\n\n"):
        text_fin = text_fin[2:]

    return (title, text_fin)

def get_json_from_llm(llm_response):
    """
    It cleans the response of an LLM from wrong stuff, 
    if it should be interpreted as JSON.
    """
    try:
        return json.loads(llm_response.replace("```json", "").replace("```", "").replace("\n", " ").strip())
    except Exception:
        return []
    
def get_whisper_prompt(lang, account_cd):
    jarg = get_user_jargon(account_cd)
    if jarg == "" and prompt_mapping.get(lang) is None:
        return NotGiven()
    else:
        return prompt_mapping.get(lang, "") + " - " + jarg
    
def remove_hallucinations(lang, text):
    new_text = text
    local_hallucinations = hallucination_mapping.get(lang, [])
    # If no language is specified, remove all hallucinations
    if len(local_hallucinations) == 0:
        local_hallucinations = list(chain.from_iterable(hallucination_mapping.values()))
    for l in local_hallucinations:
        new_text = re.sub(l, "", new_text, flags=re.IGNORECASE)
    return new_text

def get_meeting_summarization_prompt(lang, translation_fl, account_cd):
    """
    Get LLM prompt for summary generation
    """
    lang_label = get_language_label(lang)
    user_context = get_user_context(account_cd)

    if lang != "":
        if translation_fl == 1:
            language_adj = f"""The content was supposedly transcribed to English. The summary should be absolutely written in English."""
        else:
            language_adj = f"""The user indicated that the content is in {lang_label}. The summary should be written in {lang_label}."""
    else:
        language_adj = """The content can be in any language and may also involve multiple 
languages simultaneously. The summary should be returned in the prevalent language occurring in the transcription."""

    prompt = f"""You are provided with the transcription of a video or audio content, uploaded by an user.
{user_context}

Your task is to craft a summary that highlights the general context of
the discussion: start with one sentence with the languages used in the transcription (and a guessed percentage of such use).
Then include the context of the discussion, key points and other relevant information, conclusions and next steps, suitable for drafting minutes or a summary
from videos, debates, interviews or meetings.

In the conclusions, also include a very synthetic description of the overall sentiment of the provided transcription
(positive / neutral / not optimistic / tensions).
In the "next steps" sections, include also the due date of each "next step" (in dd/mm/yyyy format), if available. Also include the specific due time
in format (hh:MM:ss), only if it was explicitly mentioned.

Only if the content is a meeting with more than 1 active speaker, include an additional section with the names of the 
main participants, describing in a short sentence how active they were in the meeting and their perceived sentiment.
If the sentiment of the participants may not be precisely attributed to specific names, do not include the sentiment at all in this section,
but only the names. If the names are not clearly and exactly mentioned in the transcription or in the attached content,
do not include this section at all.

{language_adj}

Use markdown to provide formatting for the summary. In the produced markdown, ALWAYS include a first-level title.
The title should NOT contain the word "summary", but should refer to the original text.
If the transcription is very short (300 words or less), do NOT provide a full summary as detailed above, but rather a brief description of the included content.

Be always accurate and always stick to the provided context.
"""
    return prompt