# Linux Command Copilot: first development milestone

Streamlit UI with three fixed demo examples, advisory risk pattern checks, and an
Azure OpenAI structured-generation path. This is a new starter implementation;
the earlier generated ZIP has not been imported or verified here.

## Run in PowerShell

```powershell
cd 'C:\Users\yasha\Documents\ECE553\Term Project'
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Select Demo examples first. These work without API credentials.

## Enable Azure

Copy `.env.example` to `.env`. Set the resource endpoint, API key and deployed
model's deployment name locally. Do not post your key in chat or commit `.env`.
The deployment must support Responses and structured outputs. Restart the app
and select Azure OpenAI. Only the entered task and instructions are sent.
Azure usage can incur charges. Live integration is unverified until configured.

Reference: https://developers.openai.com/api/reference/python

## Verify

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Boundaries and next milestones

Generated commands are only displayed, never executed. Risk matching is a small
heuristic and can miss hazards or flag harmless quoted text. A read-only request
is not an enforcement boundary. No safety or correctness guarantee is provided.

Next: verify Azure generation, add Bash parse-only validation with an explicitly
configured Bash installation, and build the 25-request comparative benchmark.
No benchmark results have been collected. Windows' bash.exe launcher alone does
not establish that a usable Bash environment is installed.
