
from fastapi import FastAPI
from env import CustomerSupportEnv

app = FastAPI()
env = CustomerSupportEnv()

@app.get("/")
def root():
    return {"status": "running"}

@app.post("/reset")
def reset():
    res = env.reset()
    return {
        "observation": res.observation.dict(),
        "reward": res.reward,
        "done": res.done
    }
