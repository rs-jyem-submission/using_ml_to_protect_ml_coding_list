import json
import subprocess
import time
import os

# Load the configuration file
with open('config.json', 'r') as config_file:
    config = json.load(config_file)

# Extract the CLIENTS_AND_PORTS from the config
clients_and_ports = config.get('CLIENTS_AND_PORTS', {})

# Path to the virtual environment's activation script
venv_activate_script = '../venv3/bin/activate'
working_directory = '/Users/raunaksingh/Documents/BCA/2024/cs_research/using_ml_to_protect_ml_project/using_ml_to_protect_ml_implementation/distributed_system'

# AppleScript to open a new Terminal window and run a command
def open_terminal_window(command):
    applescript = f'''
    tell application "Terminal"
        do script "cd {working_directory} && source {venv_activate_script} && {command}"
    end tell
    '''
    subprocess.run(['osascript', '-e', applescript])

# Function to run commands for each client in Terminal
def run_for_client(client, port):
    if int(client) <= 2:
        return None

    print(f"Running for client {client} with port {port}")
    
    # First, open the Terminal window for main_server.py and run it
    open_terminal_window(f"python main_server.py {client}")
    
    # Add a slight delay to ensure the server starts
    time.sleep(2)  # Adjust the time as necessary
    
    # Then, open the Terminal window for client.py and run it
    open_terminal_window(f"python client.py {client} && exit")

# Main function to loop through all clients
def main():
    os.system(f"cd {working_directory} && python data_prep.py")

    for client, port in clients_and_ports.items():
        run_for_client(client, port)

# Run the main function
if __name__ == "__main__":
    main()
