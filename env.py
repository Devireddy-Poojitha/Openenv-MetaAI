
from pydantic import BaseModel
from typing import Dict

class Observation(BaseModel):
    customer_message: str
    last_reply: str

class Action(BaseModel):
    reply: str

class StepResult(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: Dict = {}

class CustomerSupportEnv:
    def __init__(self):
        self.initial = "My order is delayed. I want a refund."
        self.done = False

    def reset(self):
        self.done = False
        return StepResult(
            observation=Observation(customer_message=self.initial,last_reply=""),
            reward=0.0,
            done=False
        )

    def step(self, action: Action):
        text = action.reply.lower()
        reward = 0.0

        if "sorry" in text:
            reward += 0.3
        if "refund" in text:
            reward += 0.4
        if "delay" in text:
            reward += 0.3

        if reward >= 0.9:
            self.done = True

        return StepResult(
            observation=Observation(customer_message=self.initial,last_reply=action.reply),
            reward=reward,
            done=self.done,
            info={}
        )

    def state(self):
        return {"state": self.initial}
