# Base image from Apify (https://hub.docker.com/r/apify/actor-python).
FROM apify/actor-python:3.14

# Copy only requirements first so dependency installation is cached.
COPY --chown=myuser:myuser requirements.txt ./

RUN echo "Python version:" \
 && python --version \
 && echo "Pip version:" \
 && pip --version \
 && echo "Installing dependencies:" \
 && pip install -r requirements.txt \
 && echo "All installed Python packages:" \
 && pip freeze

# Copy the source code.
COPY --chown=myuser:myuser . ./

# Fail the build early if the source does not compile.
RUN python -m compileall -q src/

# Run the Actor package (src/__main__.py) exactly once.
CMD ["python3", "-m", "src"]
