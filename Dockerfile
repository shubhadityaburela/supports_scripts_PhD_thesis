FROM condaforge/miniforge3:latest

WORKDIR /app

COPY environment.yml .

RUN mamba env create -f environment.yml && \
    mamba clean -afy

COPY . .

ENTRYPOINT ["conda", "run", "--no-capture-output", "-n", "helper", "python", "main.py"]