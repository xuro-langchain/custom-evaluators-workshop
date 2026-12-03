# A plain Python image, so that Harbor can install and run the agent inside the sandbox.
# The build context is this `environment/` folder.
FROM python:3.12-slim

WORKDIR /app

# The month's two files, and an empty folder for the agent's answer.
COPY data/ /app/data/
RUN mkdir -p /app/output
