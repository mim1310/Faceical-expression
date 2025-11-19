# Import necessary library
import subprocess

# Command to freeze the current environment dependencies to requirements.txt
with open("requirements.txt", "w") as req_file:
    subprocess.run(["pip", "freeze"], stdout=req_file)

"requirements.txt file has been updated with the current environment's dependencies."
