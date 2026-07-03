# Tensor_Decomposition

Small collection of example scripts demonstrating tensor decomposition approach.

---

## Step 1: Install Docker

Docker provides the virtual environment that runs the code.

1. **Download Docker Desktop:** Go to the [Docker Desktop Official Website](https://www.docker.com/products/docker-desktop/) and download the installer for your operating system (Windows, Mac, or Linux).
2. **Install and Run:** Run the installer and follow the standard on-screen prompts.
3. **Crucial:** Once installation is complete, launch the **Docker Desktop** application and keep it running in the background.

---

## Step 2: Open Your Terminal & Project Directory

1. Unzip and place this repository onto your machine.
2. Open your command line interface:
   * **Windows:** Open **Command Prompt** or **PowerShell**.
   * **macOS / Linux:** Open **Terminal**.
3. Navigate (`cd`) into your extracted project folder. For example:
   ```bash
   cd path/to/your/extracted-folder/
   ```
   
## Step 3: Build the Docker environment

You fill find ```Dockerfile``` in that repo. Build the environment (might take a few minutes) with:
```bash
docker build -t helper .
```


## Step 4: Run the docker environment 
Run the simulations and save outputs according to your machine. 
* Windows command prompt : 
```bash 
docker run --rm -v "%cd%:/app" helper --run "Figure_1_1"
```
* Windows power shell : 
```bash 
docker run --rm -v  "${PWD}:/app" helper --run "Figure_1_1"
```
* mac/Linux terminal: 
```bash 
docker run --rm -v "$(pwd):/app" helper --run "Figure_1_1"
``` 
The options for arguments set after --run
* ```Figure_1_1```, 
* ```Figure_1_2```, 
* ```Figure_1_6_1_7```

for emulating the pictures shown in the Introduction section of the thesis. 