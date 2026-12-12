cv_analyzer
| _.env
| _.dockerignore
| _Dockerfile
| _requirements.txt
| _cv_analyzer.py
| _app.py


bash
> docker build -t ai-cv-screener .
> docker run -d -p 8501:8501 --env-file .env --name cv-screener ai-cv-screener


---------http://localhost:8501-------------

