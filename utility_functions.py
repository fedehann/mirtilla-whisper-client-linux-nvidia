"""
These functions are adapted from utils.py, shared across the server-side repositories
"""

import os
import tiktoken
import numpy as np
import asyncio
import datetime
import re
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import hashlib
from openai import AzureOpenAI, NotFoundError, RateLimitError, AsyncAzureOpenAI, APIConnectionError
import time

# ----- Completion endpoints -----
# Sweden Central
client_compl_1 = AzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_LLM", "xxxx"), api_version = os.environ.get("OPENAI_API_VERSION_GPT", "xxxx"), max_retries = 0)
# West Europe
client_compl_2 = AzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_BACKUP", "xxxx"), api_version = os.environ.get("OPENAI_API_VERSION_GPT", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT_BACKUP", "xxxx"), max_retries = 0)
# Switzerland North
client_compl_3 = AzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_EMB", "xxxx"), api_version = os.environ.get("OPENAI_API_VERSION_GPT", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT_EMB", "xxxx"), max_retries = 0)

# ----- Embedding endpoints -----
# Sweden Central
client_emb = AzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_LLM", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "xxxx"), max_retries = 0)
client_emb_async = AsyncAzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_LLM", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "xxxx"), max_retries = 0)  
# Switzerland North
client_emb_alt = AzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_EMB", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT_EMB", "xxxx"), max_retries = 0)
client_emb_alt_async = AsyncAzureOpenAI(api_key = os.environ.get("AZURE_OPENAI_API_KEY_EMB", "xxxx"), azure_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT_EMB", "xxxx"), max_retries = 0)  

def str_to_list(str):
    # Convert the string representation of the list to an actual list
    out = str.replace("[", "").replace("]", "").replace("'", "").replace('"', "").replace(" ", "").split(",")
    if out == ['']:
        return []
    return out

def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()

def log_message(message, elaboration_id = None, segment_id = None):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if elaboration_id is not None:
        log_str = f"[{timestamp}] [Elaboration ID: {elaboration_id}] {message}"
    elif segment_id is not None and elaboration_id is not None:
        log_str = f"[{timestamp}] [Elaboration ID: {elaboration_id}] [Segment ID: {segment_id}] {message}"
    else:
        log_str = f"[{timestamp}] {message}"
    
    print(log_str)
    
    # Save log to file
    log_file_path = os.path.join(os.getcwd(), "client_log.txt")
    with open(log_file_path, "a") as log_file:
        log_file.write(log_str + "\n")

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

def encrypt_bytes(data, key):
    nonce = get_random_bytes(12)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=16)
    encrypted, tag = cipher.encrypt_and_digest(data)
    return tag + nonce + encrypted

async def _get_single_embedding(used_client, embedding_input, account_cd):
    resp = await used_client.embeddings.create(
        input = embedding_input,
        model = os.environ["MI_EMB_MODEL"],
        encoding_format = "float",
        dimensions = 1536
    )
    embedding = np.array(resp.data[0].embedding)
    return embedding

def split_string_by_token_limit(text, limit, encoding):
    tokens = encoding.encode(text)
    chunks = [tokens[i : i + limit] for i in range(0, len(tokens), limit)]
    out = [encoding.decode(chunk) for chunk in chunks]
    return out

def split_string_with_overlap(text, chunk_size, overlap):
    chunks = []
    i = 0
    while i < len(text):
        chunk = text[i:i + chunk_size]
        chunks.append(chunk)
        if len(chunk) < chunk_size:
            break
        i += chunk_size - overlap
    return chunks

def markdown_text_splitter(markdown_text, chunk_size=1000, overlap=100, min_chunk_size=500):
    """
    It splits the Markdown by considering sections and horizontal separators,
    unless the resulting chunk is smaller than the indicated minimum. If it is larger,
    the paragraph is also splitted, with an overlapping.
    """
    
    heading_matches = [m.start() for m in re.finditer(r'^(#{1,6} .*)', markdown_text, re.MULTILINE)]
    separator_matches = [m.start() for m in re.finditer(r'^\s*\*{3,}\s*$', markdown_text, re.MULTILINE)]
    split_points = sorted(set(heading_matches + separator_matches))
    if not split_points or split_points[0] != 0:
        split_points = [0] + split_points

    # Filter out split points that would create too-small chunks
    filtered_split_points = [split_points[0]]
    for i in range(1, len(split_points)):
        prev = filtered_split_points[-1]
        curr = split_points[i]
        if curr - prev >= min_chunk_size:
            filtered_split_points.append(curr)

    # Always ensure the end of the text is a split point
    if filtered_split_points[-1] != len(markdown_text):
        filtered_split_points.append(len(markdown_text))

    chunks = []
    for i in range(len(filtered_split_points) - 1):
        start = filtered_split_points[i]
        end = filtered_split_points[i + 1]
        section = markdown_text[start:end]
        section_len = len(section)
        if section_len <= chunk_size:
            chunks.append(section)
        else:
            section_start = 0
            while section_start < section_len:
                chunk_end = min(section_start + chunk_size, section_len)
                chunk = section[section_start:chunk_end]
                chunks.append(chunk)
                if chunk_end == section_len:
                    break
                section_start += chunk_size - overlap

    return chunks

async def cached_embedding(hash, prev_hashes_map, prev_embeddings):
    old_id = prev_hashes_map[hash]
    return prev_embeddings[old_id]

async def limited_embedding(inp, account_cd):
    try:
        try:
            return await _get_single_embedding(client_emb_async, inp, account_cd)
        except APIConnectionError:
            await asyncio.sleep(0.1)
            try:
                return await _get_single_embedding(client_emb_async, inp, account_cd)
            except APIConnectionError:
                await asyncio.sleep(0.3)
                try:
                    return await _get_single_embedding(client_emb_async, inp, account_cd)
                except APIConnectionError:
                    await asyncio.sleep(1)
                    return await _get_single_embedding(client_emb_async, inp, account_cd)        
    except RateLimitError:
        try:
            return await _get_single_embedding(client_emb_alt_async, inp, account_cd)
        except APIConnectionError:
            await asyncio.sleep(0.1)
            try:
                return await _get_single_embedding(client_emb_alt_async, inp, account_cd)
            except APIConnectionError:
                await asyncio.sleep(0.3)
                try:
                    return await _get_single_embedding(client_emb_alt_async, inp, account_cd)
                except APIConnectionError:
                    await asyncio.sleep(1)
                    return await _get_single_embedding(client_emb_alt_async, inp, account_cd)

    
async def get_embedding_async(embedding_input, account_cd, chunking_strategy = "base", prev_hashes = [], prev_embeddings = []):
    tt_enc = tiktoken.encoding_for_model(os.environ["MI_EMB_MODEL"])
    if chunking_strategy == "base":
        embedding_inputs = split_string_by_token_limit(embedding_input, int(os.environ["MI_EMB_MAX_INPUT_TOKENS"]), tt_enc)
    elif chunking_strategy == "meeting_transcription":
        embedding_inputs = split_string_with_overlap(embedding_input, 5000, 100)
    elif chunking_strategy == "meeting_summary":
        embedding_inputs = split_string_with_overlap(embedding_input, 6000, 50)
    elif chunking_strategy == "note":
        embedding_inputs = markdown_text_splitter(embedding_input, 2500, 50, 1000)
    elif chunking_strategy == "request":
        embedding_inputs = split_string_with_overlap(embedding_input, 6000, 50)

    prev_hashes_map = {ph: pi for pi, ph in enumerate(prev_hashes)}
    new_hashes = [sha256(emb) for emb in embedding_inputs]

    # Prepare all coroutines
    coroutines = [
        limited_embedding(inp, account_cd) if new_hashes[i] not in prev_hashes else cached_embedding(new_hashes[i], prev_hashes_map, prev_embeddings)
        for i, inp in enumerate(embedding_inputs)
    ]

    # Gather results with concurrency limit
    max_batch_size = 10
    results = []
    for i in range(0, len(coroutines), max_batch_size):
        batch = coroutines[i:i+max_batch_size]
        results.extend(await asyncio.gather(*batch))

    return [results, embedding_inputs, new_hashes]

def check_preliminary_llm_max_string(context_string):
    llm_max_char_limit = int(os.environ["LLM_MAX_CONTEXT_WINDOW"]) * 5
    str_len = len(context_string) 
    if str_len > llm_max_char_limit:
        return {
            "response": "Error: context is too long (preliminary string check)",
            "response_status": "error",
            "response_type": "context_too_long"
        }
    else:
        return {
            "response": "Preliminary check ok",
            "response_status": "ok",
            "response_type": "preliminary_check_success"
        }
    
def _try_completion(client, messages, model_type, force_standard_model = False, force_alternative_model = False):
    """
    This function implements the basic retry policy, to prevent transient API Connection errors.
    """

    # If the standard model is forced
    if force_standard_model:
        try:
            resp = client.chat.completions.create(
                model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                messages = messages,
                temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                )
        except APIConnectionError:
            time.sleep(0.2)
            try:
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
            except APIConnectionError:
                time.sleep(1)
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
        return resp
    
    # If the alternative model is forced
    if force_alternative_model:
        try:
            resp = client.chat.completions.create(
                model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                messages = messages,
                temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                )
        except APIConnectionError:
            time.sleep(0.2)
            try:
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
            except APIConnectionError:
                time.sleep(1)
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
        return resp
    
    # Residual condition
    try:
        try:
            resp = client.chat.completions.create(
                model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                messages = messages,
                temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                )
        except APIConnectionError:
            time.sleep(0.2)
            try:
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
            except APIConnectionError:
                time.sleep(1)
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
                
    except NotFoundError:
        try:
            resp = client.chat.completions.create(
                model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                messages = messages,
                temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                )
        except APIConnectionError:
            time.sleep(0.2)
            try:
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
            except APIConnectionError:
                time.sleep(1)
                resp = client.chat.completions.create(
                    model = os.environ["MI_LLM_MODEL_ALT"] if model_type == "large" else os.environ["MI_LLM_SMALL_MODEL_ALT"],
                    messages = messages,
                    temperature = float(os.environ["MI_LLM_GLOBAL_TEMPERATURE"])
                    )
            
    return resp
    
def attempt_completion(client, messages, model_type, force_standard_model = False, force_alternative_model = False):
    if not isinstance(client, list):
       resp = _try_completion(client, messages, model_type = model_type, force_standard_model = force_standard_model, force_alternative_model = force_alternative_model)
    else:
        try:
            resp = _try_completion(client[0], messages, model_type = model_type, force_standard_model = force_standard_model, force_alternative_model = force_alternative_model)
        except RateLimitError:
            try:
                resp = _try_completion(client[1], messages, model_type = model_type, force_standard_model = force_standard_model, force_alternative_model = force_alternative_model)
            except RateLimitError:
                resp = _try_completion(client[2], messages, model_type = model_type, force_standard_model = force_standard_model, force_alternative_model = force_alternative_model)
        
    text = resp.choices[0].message.content
    prompt_tokens = resp.usage.prompt_tokens
    completion_tokens = resp.usage.completion_tokens
    return {
        "text": text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens
    }

def run_completion(messages, model_type = "large"):
    # First, we try with the standard model, switching to the alternative one only if the standard one does not exist
    try:
        return attempt_completion(
        [
            client_compl_1,
            client_compl_2,
            client_compl_3
            ], 
            messages,
            model_type = model_type
        )
    except RateLimitError:
        # As a backup, we switch to the alternative model, if every available instance of the standard one reached rate limit
        return attempt_completion(
        [
            client_compl_1,
            client_compl_2,
            client_compl_3
            ], 
            messages,
            model_type = model_type,
            force_alternative_model = True
        )