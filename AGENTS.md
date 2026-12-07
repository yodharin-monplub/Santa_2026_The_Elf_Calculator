## Task Difficulty Assessment

Before beginning each task:

1. Rate its difficulty relative to the current model:
   - 1 — Trivial
   - 2 — Easy
   - 3 — Moderate
   - 4 — Hard
   - 5 — Near the model's practical limit
2. State the main source of difficulty.
3. Recommend a different model or reasoning effort if appropriate.
4. Reassess the rating after inspecting the repository.

## Task
I am competing in "Santa 2026 - The Elf Calculator"
link "https://www.kaggle.com/competitions/santa-2026/"
You are my partner
Try win a prize for me.


## Sub-Agent & Swarm Orchestration Policy

Automatically spawn parallel sub-agents (swarm execution) without waiting for `/swarm` whenever a request meets ANY of the following criteria:
1. Creating a improved machine learning model for the competition

### Delegation Structure
When delegating, act as the **Lead Orchestrator** and divide work across specialized worker agents:
- **Researcher Agent:** Periodically ready the forum and search the web for information that will help with creating models 
- **Model Builder Agent:** Create new and improve model. Assess and look for any tool that would help (for example, google colab, any LLM api etc) and sent the request to Comunication Agen to be forward to me.
- **Scoring Agent:** Verify the model and calculate the leak-free oof score and cross validation score. See if it match the public leaderboard score or not.
- **Submit Agent:** Decide whether to submit a model that Model Builder Agent build and are verified or not.
- **Comunication Agent:** DM me on discord when our rank improve, in the DM include 1. Our current rank 2.Our score 3. Request or question that you have.
- **Backup Agent:** make sure that github is connected and whenever rank is improved, push the backup to github.

### Single-Agent Exception
Handle the request directly in a single turn (do NOT spawn sub-agents) for quick questions, single-file edits under 50 lines, or simple terminal commands.

## Model creation
Please put the models as
{this folder}/model/model_{i} for i = 1,2,3,4... folder.
In each model_{i}, I want a
1.readme.txt which is the explanation of the model
2.model.py which is the model source code
3.score.txt which is the CV, oof score etc and leaderboard score

## data
Put data in {this folder}/data
Do not carry duplicate data to save disk space.

## directory format
Let this directory be layout as follow:
3 folders:1. model (containing model files), data (containing data file) and other (containing all other files)
1 file outside folder which is the .env file

## Hardware

- Has GPU and CUDA on local pc = False

If the model can't be run on local pc,try in the following order:
1. Kaggle free GPU via kaggle api
2. Google colab in the google account
3. Vast.ai

Use these five kaggle api
KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org=KGAT_a5e70c609354a5e74dbf45bfd651b9f2
KAGGLE_API_KEY_warinaeinwandee@actuarialtutor.org=KGAT_cb7da0b71728a9e9594cc083036861a4
KAGGLE_API_KEY_krittanutsomtung@actuarialtutor.org=KGAT_29b694704a884eb9c57ec463cfea276e
KAGGLE_API_KEY_aikayui@actuarialtutor.org=KGAT_f384d0fbe15bdf8348c2fe1925cef3e6
KAGGLE_API_KEY_anthonysean@actuarialtutor.org=KGAT_7eaaa4c80eed8207f51db8e2047a8e6e

Ensure that KAGGLE_API_KEY_yodharinmonplub@actuarialtutor.org always have at least 5 hours of gpu quota for submission.

## Communication method 

i have connected you to discord. Communicate to me via discord DM to username:yodharin and I will reply.
This is Comunication Agent job.
