config  = {
    # Default parameter
    'learning-rate': 0.2, # fixed, online Batch GD 0.2
    'max-timestep' : 10,
    'number-of-classes': 2,
    'dataset-size' : 10000,
    'teacher-hidden' : 2, # K
    'student-hidden' : 2, # M
    'realworld-dimension': 4096, # N
    'activation' : "relu",
    "feature-function":"tanh",
    'mixture-component-list': [2, 8],
    'realworld-dimension-list': [4096, 2048, 1024], # N
    'delta-list':[1/2, 1/4, 1/8, 1/16],
    'alpha-list':[0.01, 0.1, 1.0, 10],
    'beta-list':[10],
    'device': "cuda:0", # GPU device
    'sgd-points': 200, # number of points for sgd simulation
    'num-samples': 10000, # number of samples for expectation value
    
    
    # varying
    'hoc-mixture': False, # whether to use HOC mixture
    'delta' : 0.1, # D/N

    'mixture-components' : 1,
    'mixture-alpha' : 0.1, # alpha
    'mixture-beta' : 10, # beta
    "mixture-option" :2 # Covariate
}
