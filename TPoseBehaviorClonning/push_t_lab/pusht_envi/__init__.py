from gym.envs.registration import register

register(
    id='pusht-v0',
    entry_point='pusht_env.pusht_env:PushTEnv',
    max_episode_steps=200,
    reward_threshold=1.0
)