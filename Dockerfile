FROM python:3.10-slim

ARG MODEL_PATH
ARG LABELS_PATH 

ENV PYTHONPATH="home/user/:$PYTHONPATH"
ENV MODEL_PATH=${MODEL_PATH}

RUN echo 'MODEL PATH IS' ${MODEL_PATH}
RUN groupadd -g 1000 user && useradd -u 1000 -g 1000 -m user

RUN chown -R user:user /home/user
WORKDIR /home/user

COPY telemanom /home/user/telemanom
COPY requirements.txt /home/user/
COPY example.py /home/user/
COPY config.yaml /home/user/


COPY ${MODEL_PATH} /home/user/${MODEL_PATH}
COPY ${LABELS_PATH} /home/user/${LABELS_PATH}
RUN pip install --ignore-installed -r requirements.txt --no-cache-dir

USER 1000

ENTRYPOINT ["gunicorn", "-b", ":8000", "telemanom.wsgi:app"]

EXPOSE 8000

