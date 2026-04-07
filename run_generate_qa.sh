#!/bin/bash
docker compose run --rm qlora-trainer python /app/generate_qa.py "$@"
