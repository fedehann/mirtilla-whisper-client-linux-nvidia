import client_env
from client_env import http, ELABORATIONS_AT_A_TIME
import os
import utility_functions as ut
import time
import traceback

def get_failed_elaborations():
    elaborations = http.get(
        os.environ["FAPP_SERV_GIVER"] + "get_async_failed_jobs/" + str(ELABORATIONS_AT_A_TIME),
        
        headers = {
            "servercd": os.environ["SERVER_CODE"],
            "serverkey": os.environ["HELPER_SERVER_KEY"]
        },

        timeout = 60
    )
    elaborations.raise_for_status()
    resp_elab = elaborations.json()
    return resp_elab["data"]

def send_failure_notification(account_cd, elaboration_id, status_fl):

    if status_fl == 3:
        error_msg = f"""
This seems an internal Mirtilla error. Please contact support, by 
<a href="{os.environ["BASE_URL"]}/ms/support">visiting this page</a>.
"""

    elif status_fl == 4:
        error_msg = f"""
You exceeded your meeting limits. Hence, this meeting may not be saved to your account.
Please delete some of your old meetings or <a href="{os.environ["BASE_URL"]}/ms/mySubscription">upgrade your account</a>.
        """

    elif status_fl == 5:
        error_msg = f"""
You exceeded your meeting transcriptions! Hence, this meeting may not be saved to your account.
Please <a href="{os.environ["BASE_URL"]}/ms/mySubscription">upgrade your account</a> if you really need this!
        """

    elif status_fl == 6:
        error_msg = f"""
Something went wrong with our large language model.
Please contact support by <a href="{os.environ["BASE_URL"]}/ms/support">visiting this page</a>.
<a href="{os.environ["BASE_URL"]}/ms/support">visiting this page</a>.
        """

    resp = http.post(
                    os.environ["FAPP_SERV_GIVER"] + "async_send_email",

                    headers = {
                        "servercd": os.environ["SERVER_CODE"],
                        "serverkey": os.environ["HELPER_SERVER_KEY"],
                        'Content-type': 'application/json'
                    },
                    json = {
                        "account_cd": account_cd,
                        "message_subject": "Mirtilla - Transcription error!",
                        "message_content": f"""
                        We are sorry! An error occurred when running your meeting transcription with queue.
                        <br/><br/>
                        {error_msg}
                        """,
                        "message_type": "failure",
                        "elaboration_id": elaboration_id
                    },
                    timeout = 60
                )
    out_json = resp.json()

    if out_json["response_status"] != "ok":
        raise ValueError("Error in sending email")
    
def process_failure_notifications():
    
    failed_elaborations = get_failed_elaborations()

    if len(failed_elaborations) == 0:
        ut.log_message("No failed elaboration found")
        return

    for elab in failed_elaborations:
        # Wait for 5 seconds.
        time.sleep(5)
        try:
            ut.log_message("Sending failure email...", elab["elaboration_id"])
            send_failure_notification(int(elab["account_cd"]), elab["elaboration_id"], int(elab["status_fl"]))
        except Exception as err:
            ut.log_message("Error in sending failure email", elab["elaboration_id"])
            print(traceback.format_exc())

def failure_runner():
    while True:
        ut.log_message("Failure pipeline started")
        # Failure pipeline
        process_failure_notifications()
        ut.log_message("Failure pipeline finished")
        ut.log_message("Failure runner waiting...")
        time.sleep(120)

if __name__ == "__main__":
    # Run failure process
    try:
        failure_runner()
    except Exception as err:
        ut.log_message("General uncaught exception! Restarting infinite loop... - " + err)
        time.sleep(60)
        failure_runner()