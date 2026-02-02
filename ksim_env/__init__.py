from gymnasium.envs.registration import register

register(
    id="KsimEnv-V0",
    entry_point="ksim_env.envs:KsimEnv",
    kwargs={}
)

register(
    id="KsimEnv-V1",
    entry_point="ksim_env.envs:KsimEnv_V1",
    kwargs={}
)

register(
    id="KsimMaskEnv-V0",
    entry_point="ksim_env.envs:KsimMaskEnv",
    kwargs={}
)

register(
    id='KsimMultiEnv-V2',
    entry_point='ksim_env.envs:KsimEnvMultiService', 
    kwargs={}
)