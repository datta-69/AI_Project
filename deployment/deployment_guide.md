# Local container deployment

The supplied Compose configuration is deliberately loopback-only and targets
Linux hosts, where host networking preserves the application's existing
loopback and trusted-local-Host checks for history and analytics. Those checks
are not authentication. It is not a public deployment configuration and does
not provide user authentication or multi-user authorization.

1. Install Docker Engine and the Compose plugin.
2. Install project dependencies and prepare the dataset:

   ```bash
   python -m pip install -r requirements.txt
   python -m scripts.download_datasets
   python -m scripts.prepare_datasets
   python -m machine_learning.src.train_classical
   ```

3. Start the container from the repository root:

   ```bash
   docker compose -f deployment/docker-compose.yml up --build
   ```

4. Open `http://127.0.0.1:5000`. Stop with `docker compose -f
   deployment/docker-compose.yml down`.

The model directory is mounted read-only and the SQLite instance directory is
mounted separately from public assets. Back up the database with
`python -m scripts.backup_database` before maintenance. Do not expose this
service through a public reverse proxy without a separate security review,
authentication, authorization, rate limiting, and trusted-proxy design.

Host networking is not portable to every Docker Desktop setup. On macOS or
Windows, run the documented local Python application directly unless the
container networking and loopback policy have been independently validated.
