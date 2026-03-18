import client_env
import os
from azure.storage.blob import BlobClient
import ai_refinements_client as ref
import time
import utility_functions as ut
import asyncio 
from openai import NotGiven, BadRequestError
import base64
import json
import zlib
import pickle
import traceback
from random import randint
import subprocess
import uuid
import sys

from client_env import http
from client_env import ELABORATIONS_AT_A_TIME

class WhisperSegment:
    def __init__(self, id, start, end, text):
        self.id = id
        self.start = start
        self.end = end
        self.text = text

def get_elaborations():
    elaborations = http.get(
        os.environ["FAPP_SERV_GIVER"] + "get_async_jobs/" + str(ELABORATIONS_AT_A_TIME),
        headers = {
            "servercd": os.environ["SERVER_CODE"],
            "serverkey": os.environ["HELPER_SERVER_KEY"]
        },
        timeout = 60
    )
    elaborations.raise_for_status()
    resp_elab = elaborations.json()
    return resp_elab["data"]

def check_transcription_limit(account_cd, elaboration_id, meeting_length):
    resp = http.post(
        os.environ["FAPP_SERV_GIVER"] + "helper_check_transcription_limits",
            headers = {
                "servercd": os.environ["SERVER_CODE"],
                "serverkey": os.environ["HELPER_SERVER_KEY"],
                'Content-type': 'application/json'
            },
            json = {
                "meeting_seconds": meeting_length,
                "elaboration_id": elaboration_id,
                "account_cd": account_cd
            },
            timeout = 30
        )
    resp.raise_for_status()
    out_json = resp.json()
    return out_json

def check_history_limit(account_cd, elaboration_id):
    resp = http.post(
        os.environ["FAPP_SERV_GIVER"] + "helper_check_meeting_history",
        headers = {
            "servercd": os.environ["SERVER_CODE"],
            "serverkey": os.environ["HELPER_SERVER_KEY"],
            'Content-type': 'application/json'
        },
        json = {
            "elaboration_id": elaboration_id,
            "account_cd": account_cd
        },
        timeout = 30
        )
    resp.raise_for_status()
    out_json = resp.json()
    return out_json
        
def update_server_status(account_cd, elaboration_id, new_status_fl, increase_retries = 0, notified_fl = 0):
    """
    Status:
    0 - Pending
    1 - Processing
    2 - Completed
    3 - General error
    4 - Error for history limit
    5 - Error for transcription limit
    6 - Error for max length exceeded
    98 - Error in sending success notification
    99 - Error in sending failure notification
    """
    resp = http.post(
            os.environ["FAPP_SERV_GIVER"] + "helper_update_status",
            headers = {
                "servercd": os.environ["SERVER_CODE"],
                "serverkey": os.environ["HELPER_SERVER_KEY"]
            },
            json = {
                "account_cd": account_cd,
                "elaboration_id": elaboration_id,
                "status_fl": new_status_fl,
                "increase_retries": increase_retries,
                "notified_fl": notified_fl
            },
            timeout = 30
        )
    
    if(new_status_fl) == 3:
        ut.log_message("An error occurred!")

    resp.raise_for_status()
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error updating status")

def send_server_log(msg, level, elaboration_id, account_cd, traceback = ""):
    resp = http.post(
                os.environ["FAPP_SERV_GIVER"] + "send_log",
                headers = {
                    "servercd": os.environ["SERVER_CODE"],
                    "serverkey": os.environ["HELPER_SERVER_KEY"],
                    'Content-type': 'application/json'
                },
                json = {
                    "endpoint": "whisper_server_" + os.environ["SERVER_CODE"],
                    "message": msg,
                    "level": level,
                    "elaboration_id": elaboration_id,
                    "account_cd": account_cd,
                    "traceback": traceback
                },
                timeout = 30
            )
    
    resp.raise_for_status()
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        ut.log_message("Error sending log to server", elaboration_id)

def register_transcription_usage(account_cd, elaboration_id, trans_seconds, borrowed_fl = 0):
    resp = http.post(
                    os.environ["FAPP_SERV_GIVER"] + "helper_register_transcription_usage",
                    headers = {
                        "servercd": os.environ["SERVER_CODE"],
                        "serverkey": os.environ["HELPER_SERVER_KEY"],
                        'Content-type': 'application/json'
                    },
                    json = {
                        "elaboration_id": elaboration_id,
                        "account_cd": account_cd,
                        "trans_seconds": trans_seconds,
                        "borrowed_fl": borrowed_fl
                    },
                    timeout = 30
                )
    
    resp.raise_for_status()
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error registering transcription usage")

def register_embedding_usage(account_cd, elaboration_id, embedding_input):
    resp = http.post(
                    os.environ["FAPP_SERV_GIVER"] + "helper_register_async_embedding_usage",
                    headers = {
                        "servercd": os.environ["SERVER_CODE"],
                        "serverkey": os.environ["HELPER_SERVER_KEY"],
                        'Content-type': 'application/json'
                    },
                    json = {
                        "elaboration_id": elaboration_id,
                        "account_cd": account_cd,
                        "embedding_input": embedding_input
                    },
                    timeout = 30
                )
    
    resp.raise_for_status()
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error registering embedding usage")

def register_completion_usage(account_cd, elaboration_id, input_tokens, output_tokens):
    resp = http.post(
                    os.environ["FAPP_SERV_GIVER"] + "helper_register_async_completion_usage",
                    headers = {
                        "servercd": os.environ["SERVER_CODE"],
                        "serverkey": os.environ["HELPER_SERVER_KEY"],
                        'Content-type': 'application/json'
                    },
                    json = {
                        "elaboration_id": elaboration_id,
                        "account_cd": account_cd,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens
                    },
                    timeout = 30
                )
    
    resp.raise_for_status()
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error registering completion usage")

def sanitize_numpy(data):
    if hasattr(data, "tolist"):
        return data.tolist()
    
    if isinstance(data, list):
        return [sanitize_numpy(x) for x in data]
    
    return data

def serialize(obj):
    serialized_data = pickle.dumps(obj)
    compressed_data = zlib.compress(serialized_data)
    encoded_data = base64.b64encode(compressed_data).decode('utf-8')
    return encoded_data

def send_result(account_cd, elaboration_id, meeting_seconds, enc_title, enc_summary, enc_transcription, enc_meeting_key, enc_segments, embeddings, hash, embeddings_summary):
    clean_embeddings = sanitize_numpy(embeddings)
    clean_embeddings_summary = sanitize_numpy(embeddings_summary)
    serialized_embeddings = serialize(clean_embeddings)
    serialized_embeddings_summary = serialize(clean_embeddings_summary)

    resp = http.post(
                os.environ["FAPP_SERV_GIVER"] + "async_send_result",
                headers = {
                    "servercd": os.environ["SERVER_CODE"],
                    "serverkey": os.environ["HELPER_SERVER_KEY"],
                    'Content-type': 'application/json'
                },
                json = {
                    "elaboration_id": elaboration_id,
                    "account_cd": account_cd,
                    "meeting_seconds": meeting_seconds,
                    "enc_title": enc_title,
                    "enc_summary": enc_summary,
                    "enc_transcription": enc_transcription,
                    "enc_meeting_key": enc_meeting_key,
                    "enc_segments": enc_segments,
                    "embeddings": serialized_embeddings,
                    "embeddings_summary": serialized_embeddings_summary,
                    "hash": hash
                },
                    timeout = 60
            )
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error sending result")

def send_success_notification(account_cd, elaboration_id):
    resp = http.post(
                    os.environ["FAPP_SERV_GIVER"] + "async_send_email",
                    headers = {
                        "servercd": os.environ["SERVER_CODE"],
                        "serverkey": os.environ["HELPER_SERVER_KEY"],
                        'Content-type': 'application/json'
                    },
                    json = {
                        "account_cd": account_cd,
                        "message_subject": "Mirtilla - Meeting transcription (with queue) completed!",
                        "message_content": f"""
Congrats! One of the meetings you asked to transcribe with queue has been <b>processed correctly</b>.
<br/><br/>
Please check it out, by <a href="{os.environ["BASE_URL"]}/ms/myMeetings">visiting this page</a>.
                        """,
                        "elaboration_id": elaboration_id,
                        "message_type": "success"
                    },
                    timeout = 60
                )
    out_json = resp.json()
    if out_json["response_status"] != "ok":
        raise ValueError("Error in sending email")
    
def run_whisper_task(burl, model, total_length, translation_fl, selected_language, initial_prompt, elab_id, ib):
    
    ut.log_message("Transcribing segment via Docker (Whisper.cpp)", elab_id, ib)

    # Get temporary files
    temp_filename = f"temp_{elab_id}_{ib}_{uuid.uuid4().hex}"
    local_input_audio = f"{temp_filename}.mp3"
    container_input_audio = f"/data/{local_input_audio}"
    local_output_base = temp_filename
    
    # 2. Download Blob to disk (necessary to pass it to Docker)
    with open(local_input_audio, "wb") as f:
        BlobClient.from_blob_url(burl).download_blob().readinto(f)

    this_block_segments = []

    try:
        # Building Docker command
        # We use ffmpeg inside the container to convert mp3 -> 16khz wav on the fly
        
        # Variable arguments
        lang_arg = f"--language {selected_language}" if selected_language else "--language auto"
        trans_arg = "--translate" if str(translation_fl) == "1" else ""
        prompt_arg = f'--prompt "{initial_prompt}"' if initial_prompt else ""
        
        extra_flags = "-bs 5 -nth 0.65 -et 2.8 -np" 

        docker_cmd = [
            "docker", "run", "--rm",
            "--gpus", "all",
            "-v", f"{os.getcwd()}:/data",  
            "whisper-cpp-turbo",          
            "sh", "-c",
            f"ffmpeg -i {container_input_audio} -ar 16000 -ac 1 -c:a pcm_s16le /data/{temp_filename}.wav -y -hide_banner -loglevel error && "
            f"./whisper-cli "
            f"-m ../../models/ggml-large-v3-turbo.bin "
            f"{extra_flags} "       
            f"{lang_arg} "
            f"{trans_arg} "
            f"{prompt_arg} "
            f"--output-json "       
            f"--output-file /data/{local_output_base} " 
            f"-f /data/{temp_filename}.wav"
        ]

        result = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True
        )
        
        json_output_path = f"{local_output_base}.json"

        if result.returncode != 0 or not os.path.exists(json_output_path):
            ut.log_message(f"Whisper Failed (Code {result.returncode})", elab_id, ib)

            ut.log_message(f"STDOUT: {result.stdout}", elab_id, ib)
            ut.log_message(f"STDERR: {result.stderr}", elab_id, ib)
            raise Exception("Whisper execution failed or JSON not found")
        
        if result.returncode != 0:
            ut.log_message(f"Docker Error: {result.stderr}", elab_id, ib)
            raise Exception("Whisper Docker execution failed")

        # Parsing Results (Read the generated JSON file)
        json_output_path = f"{local_output_base}.json"
        
        if os.path.exists(json_output_path):
            with open(json_output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for i, seg in enumerate(data.get("transcription", [])):
                    offsets = seg.get("offsets", {})
                    start_ms = offsets.get("from", 0)
                    end_ms = offsets.get("to", 0)

                    w_seg = WhisperSegment(
                        id=i,
                        start=float(start_ms) / 1000.0,
                        end=float(end_ms) / 1000.0,
                        text=seg.get("text", "").strip()
                    )
                    this_block_segments.append(w_seg)
        else:
             raise Exception("Output JSON file not found")

        ut.log_message("Transcription completed", elab_id, ib)

    finally:
        # Cleanup temporary files
        for f in [local_input_audio, f"{temp_filename}.wav", f"{temp_filename}.json"]:
            if os.path.exists(f):
                os.remove(f)

    return this_block_segments

def run_whisper_task_merged(blob_urls, model, total_length, translation_fl, selected_language, initial_prompt, elab_id):
    """
    Downloads all audio blobs, concatenates them into a single WAV file via ffmpeg,
    and runs whisper-cli only once, avoiding reloading the model for each segment.
    """
    ut.log_message(f"Transcribing {len(blob_urls)} segment(s) merged via Docker (Whisper.cpp)", elab_id)

    session_id = f"{elab_id}_{uuid.uuid4().hex}"
    local_mp3_files = []
    concat_list_filename = f"temp_{session_id}_concat.txt"
    merged_wav_filename = f"temp_{session_id}_merged.wav"
    output_base = f"temp_{session_id}_out"

    # Download all blobs to disk
    for ib, burl in enumerate(blob_urls):
        local_mp3 = f"temp_{session_id}_{ib}.mp3"
        with open(local_mp3, "wb") as f:
            BlobClient.from_blob_url(burl).download_blob().readinto(f)
        local_mp3_files.append(local_mp3)
        ut.log_message(f"Downloaded segment {ib}", elab_id)

    all_segments = []

    try:
        # Build the ffmpeg concat demuxer list file
        with open(concat_list_filename, "w") as f:
            for mp3_file in local_mp3_files:
                f.write(f"file '/data/{mp3_file}'\n")

        lang_arg = f"--language {selected_language}" if selected_language else "--language auto"
        trans_arg = "--translate" if str(translation_fl) == "1" else ""
        prompt_arg = f'--prompt "{initial_prompt}"' if initial_prompt else ""
        extra_flags = "-bs 5 -nth 0.65 -et 2.8 -np"

        docker_cmd = [
            "docker", "run", "--rm",
            "--gpus", "all",
            "-v", f"{os.getcwd()}:/data",
            "whisper-cpp-turbo",
            "sh", "-c",
            f"ffmpeg -f concat -safe 0 -i /data/{concat_list_filename} -ar 16000 -ac 1 -c:a pcm_s16le /data/{merged_wav_filename} -y -hide_banner -loglevel error && "
            f"./whisper-cli "
            f"-m ../../models/ggml-large-v3-turbo.bin "
            f"{extra_flags} "
            f"{lang_arg} "
            f"{trans_arg} "
            f"{prompt_arg} "
            f"--output-json "
            f"--output-file /data/{output_base} "
            f"-f /data/{merged_wav_filename}"
        ]

        result = subprocess.run(docker_cmd, capture_output=True, text=True)

        json_output_path = f"{output_base}.json"

        if result.returncode != 0 or not os.path.exists(json_output_path):
            ut.log_message(f"Whisper Failed (Code {result.returncode})", elab_id)
            ut.log_message(f"STDOUT: {result.stdout}", elab_id)
            ut.log_message(f"STDERR: {result.stderr}", elab_id)
            raise Exception("Whisper execution failed or JSON not found")

        with open(json_output_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            for i, seg in enumerate(data.get("transcription", [])):
                offsets = seg.get("offsets", {})
                start_ms = offsets.get("from", 0)
                end_ms = offsets.get("to", 0)
                w_seg = WhisperSegment(
                    id=i,
                    start=float(start_ms) / 1000.0,
                    end=float(end_ms) / 1000.0,
                    text=seg.get("text", "").strip()
                )
                all_segments.append(w_seg)

        ut.log_message("Transcription completed", elab_id)

    finally:
        for f in local_mp3_files + [concat_list_filename, merged_wav_filename, f"{output_base}.json"]:
            if os.path.exists(f):
                os.remove(f)

    return all_segments

async def embed_meetings(input, account_cd, chunking_strategy, input_summary, chunking_strategy_summ):
    embeddings, chunks, hashes = await ut.get_embedding_async(input, account_cd, chunking_strategy)
    embeddings_summary, chunks_summary, hashes_summary = await ut.get_embedding_async(input_summary, account_cd, chunking_strategy_summ)

    return [embeddings, chunks, hashes, embeddings_summary, chunks_summary, hashes_summary]

def run_elaboration(r):

    # We load the model to VRAM only when starting an elaboration.
    # If we reach many transcriptions, it is better to move this out.

    ut.log_message("Loading model data")

    model = None 
    
    ut.log_message("Model data loaded (Virtual/Docker)")

    blob_urls = ut.str_to_list(r["segment_blob_urls"])
    elab_id = r["elaboration_id"]
    total_length = 0

    update_server_status(int(r["account_cd"]), elab_id, 1)
    ut.log_message("Elaboration started", elab_id)
    ut.log_message("Previous status flag: " + str(r["status_fl"]), elab_id)
    ut.log_message("Previous retries: " + str(r["retries_num"]), elab_id)

    # Check meetings history
    ut.log_message("Meeting history check started", elab_id)
    hist_check = check_history_limit(int(r["account_cd"]), elab_id)
    if hist_check["response_status"] != "ok":
        # No retries in this case
        update_server_status(r["account_cd"], elab_id, 4, 99)
        raise ValueError("History limit exceeded")
    ut.log_message("Meeting history check completed", elab_id)

    # Read blob properties
    for ibb, url in enumerate(blob_urls):
        try:
            ut.log_message("Reading audio properties from blob", elab_id, ibb)
            file_props = BlobClient.from_blob_url(url).get_blob_properties()
            file_size = file_props.size
            file_name = file_props.name
            mp3Duration = round(file_size * 8.0 / 128_000)
            total_length += mp3Duration
            ut.log_message("Properties read", elab_id, ibb)
            if total_length > 21_600:
                raise ValueError("Too long")
        except Exception as err:
            update_server_status(r["account_cd"], elab_id, 3, 1)
            send_server_log("Error reading audio segment properties", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
            raise Exception(err)

    # Borrow registration of usage
    register_transcription_usage(int(r["account_cd"]), elab_id, total_length, borrowed_fl = 1)

    # Check transcription limits
    ut.log_message("Transcription limit check started", elab_id)
    limit_check = check_transcription_limit(int(r["account_cd"]), elab_id, total_length)
    if limit_check["response_status"] != "ok":
        # No retries in this case
        update_server_status(r["account_cd"], elab_id, 5, 99)
        raise ValueError("Transcription limit exceeded")
    ut.log_message("Transcription limit check completed", elab_id)

    # Processing: download and transcribe all segments in a single pass
    try:
        initial_prompt = ref.get_whisper_prompt(r["selected_language"], int(r["account_cd"]))
        if isinstance(initial_prompt, NotGiven):
            initial_prompt = None

        merged_segments = run_whisper_task_merged(blob_urls, model, total_length, r["translation_fl"], r["selected_language"], initial_prompt, elab_id)

    except Exception as err:
        # This failure DOES count in attempts
        update_server_status(r["account_cd"], elab_id, 3, 1)
        send_server_log("Error reading audio segments", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
        raise Exception(err)

    # Timestamps are already absolute since whisper transcribed the unified file
    try:
        fin_segments = [
            {"start": seg.start, "end": seg.end, "text": seg.text}
            for seg in merged_segments
        ]
        transcription = " ".join([s["text"] for s in fin_segments])
    except Exception as err:
        update_server_status(r["account_cd"], elab_id, 3, 1)
        send_server_log("Error assembling transcription", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
        raise Exception(err)
    
    prompt = ref.get_meeting_summarization_prompt(r["selected_language"], r["translation_fl"], int(r["account_cd"]))

    # Preliminary check; if the transcription is too long, close down the thing.
    preliminary_check_out = ut.check_preliminary_llm_max_string(prompt + "\n\n" + transcription)

    if preliminary_check_out["response_status"] != "ok":
        update_server_status(r["account_cd"], elab_id, 6, 99)
        send_server_log("LLM Max length exceeded", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
        raise ValueError("LLM Max length exceeded")

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": transcription
                }
            ]
        }
    ]

    frame_urls = [os.environ["BASE_URL"] + "/" + u for u in ut.str_to_list(r["frame_urls"])]
    for u in frame_urls:
        messages[1]["content"].append({
            "type": "image_url",
            "image_url": {
                "url": u,
                "detail": "auto"
            }
        })

    try:
        ut.log_message("Summarization started", elab_id)
        try:
            result = ut.run_completion(messages)
        except BadRequestError as img_err:
            # Fallback to text-only summarization if there are troubles with URLs
            ut.log_message("Image download failed, retrying without images", elab_id)
            send_server_log("Image download failed, retrying without images", "async_warning", elab_id, int(r["account_cd"]), traceback=str(img_err))
            messages[1]["content"] = [c for c in messages[1]["content"] if c.get("type") != "image_url"]
            result = ut.run_completion(messages)
        title, text_fin = ref.meeting_split_title(result["text"])
        emb_input = f"""# {title}

{transcription}"""
        emb_summary = text_fin

        ut.log_message("Summarization completed", elab_id)

        ut.log_message("Embedding started", elab_id)
        embeddings, chunks, hashes, embeddings_summary, chunks_summary, hashes_summary = asyncio.run(
        embed_meetings(
            emb_input, int(r["account_cd"]), "meeting_transcription",
            emb_summary, "meeting_summary"
            )
        )
        ut.log_message("Embedding finished", elab_id)

        try:
            send_server_log(
            "Async embedding - chunks (trans): " + str(len(chunks)) +
            " | Length (trans): " + str(len(emb_input)) +
            " | Chunks (summary): " + str(len(chunks_summary)) +
            " | Length (summary): " + str(len(emb_summary))
            , "async_info",
            elab_id, int(r["account_cd"]))
        except:
            ut.log_message("Error in logging embedding to remote db", elab_id)

    except Exception as err:
        update_server_status(r["account_cd"], elab_id, 3, 1)
        send_server_log("Error in summarization", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
        raise Exception(err)

    try:

        ut.log_message("Sending data to database...", elab_id)

        key_in_bytes = bytes.fromhex(r["clear_key"])
        enc_title = ut.encrypt_bytes(title.encode("utf-8"), key_in_bytes)
        enc_summary = ut.encrypt_bytes(text_fin.encode("utf-8"), key_in_bytes)
        enc_transcription = ut.encrypt_bytes(transcription.encode("utf-8"), key_in_bytes)
        segments_str = json.dumps(fin_segments)
        enc_segments = ut.encrypt_bytes(segments_str.encode("utf-8"), key_in_bytes)
        meeting_hash = ut.sha256(transcription + " " + text_fin)

        send_result(
            account_cd=r["account_cd"],
            elaboration_id=elab_id,
            meeting_seconds=total_length,
            enc_title=enc_title.hex(),
            enc_summary=enc_summary.hex(),
            enc_transcription=enc_transcription.hex(),
            enc_meeting_key=r["enc_key"],
            enc_segments=enc_segments.hex(),
            embeddings=embeddings,
            hash=meeting_hash,
            embeddings_summary=embeddings_summary
        )

        ut.log_message("Sending data to database completed", elab_id)

        update_server_status(r["account_cd"], elab_id, 2, 1)

        ut.log_message("Blob deletion started", elab_id)

        for burl in blob_urls:
            BlobClient.from_blob_url(burl).delete_blob()

        ut.log_message("Blob deletion completed", elab_id)
        
        # We register only here the usage, at the end of the elaboration.

        ut.log_message("Registering transcription usage started", elab_id)
        register_transcription_usage(int(r["account_cd"]), elab_id, total_length)
        ut.log_message("Registering transcription usage completed", elab_id)

        ut.log_message("Registering completion usage started", elab_id)
        register_completion_usage(int(r["account_cd"]), elab_id, result["prompt_tokens"], result["completion_tokens"])
        ut.log_message("Registering completion usage completed", elab_id)

        ut.log_message("Registering embedding usage started", elab_id)
        register_embedding_usage(int(r["account_cd"]), elab_id, emb_input)
        ut.log_message("Registering embedding usage completed", elab_id)

        send_server_log("Elaboration completed", "async_info", elab_id, int(r["account_cd"]))
        
        try:
            ut.log_message("Sending success email...", elab_id)
            send_success_notification(int(r["account_cd"]), elab_id)

        except Exception as err:

            try:   
                time.sleep(10 + randint(0, 10))
                ut.log_message("Sending success email (retry)...", elab_id)
                send_success_notification(int(r["account_cd"]), elab_id)
            except Exception as err:
                # Only log this exception, don't raise any error
                send_server_log("Error in sending email notification of success", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
                update_server_status(r["account_cd"], elab_id, 98, 1, notified_fl = 0)
                ut.log_message("Error in sending success email", elab_id)
            
        ut.log_message("SUCCESS!", elab_id)

    except Exception as err:
        # This failure DOES count in attempts
        update_server_status(r["account_cd"], elab_id, 3, 1)
        send_server_log("Error in encrypting or saving data", "async_error", elab_id, int(r["account_cd"]), traceback=str(err))
        raise Exception(err)

def process_elaborations():

    try:
        data_elab = get_elaborations()
        
        if len(data_elab) == 0:
            ut.log_message("No elaboration found")
            return
        
    except Exception as err:
        ut.log_message("Error in getting elaborations from server - retrying")
        print(traceback.format_exc())
        return

    for elab in data_elab:
        try:
            run_elaboration(elab)
        except Exception as err:
            # I catch the exception because I want to skip this elaboration and go to the next one
            tb = traceback.format_exc()
            try:
                send_server_log("Elaboration skipped", "async_warning", elab["elaboration_id"], int(elab["account_cd"]), tb)
            except:
                ut.log_message(tb, elab["elaboration_id"])
            print(tb)

def main_runner():

    while True:
        # Elaboration pipeline
        try:
            # Try removing temp files if still there (temp_*.json, temp_*.wav, temp_*.mp3, temp_*.txt)
            try:
                for f in os.listdir("."):
                    if f.startswith("temp_") and (f.endswith(".json") or f.endswith(".wav") or f.endswith(".mp3") or f.endswith(".txt")):
                        os.remove(f)
            except:
                pass
            ut.log_message("Elaboration pipeline started")
            process_elaborations()
            ut.log_message("Elaboration pipeline finished")
            ut.log_message("Main runner waiting...")
            time.sleep(30 + randint(0, 30))
        except Exception as err:
            ut.log_message("Uncaught exception in processing elaborations - " + err)
        finally:
            ut.log_message("Waiting...")
            time.sleep(30 + randint(0, 30))

if __name__ == "__main__":
    # Run main process
    try:
        ut.log_message("Server started - Code: " + str(os.environ["SERVER_CODE"]))
        main_runner()
    except Exception as err:
        ut.log_message("__main__ uncaught exception! Restarting infinite loop... - " + err)
        time.sleep(60 + randint(0, 30))
        main_runner()