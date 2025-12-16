import gymnasium as gym
import numpy as np

gamma = 0.9

# 정책 평가 함수
def policy_iteration(env):
    # env.observation_space.n : 환경 객체가 에이전트에게 제공할 수 있는 state의 총 개수
    V=np.zeros(env.observation_space.n)
    pi=[0 for i in range(env.observation_space.n)] # 정책을 행동 0으로 초기화
    while True:
        oldV=V.copy()
        for state in range(env.observation_space.n):
            action=pi[state]
            prob,next_state,reward,terminated=env.unwrapped.P[state][action][0]
            v=reward+gamma*V[next_state]
            V[state]=v
        if max(np.abs(oldV-V))<1e-8:
            break