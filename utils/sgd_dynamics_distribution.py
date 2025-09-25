from utils.model import StudentNet, TeacherNet
import numpy as np
import scipy
import os
import torch
from utils.gaussian_mixture import *
from utils.orderparams import calc_centered, calc_cov, calc_asym_cov, calc_u
import time
import opt_einsum as oe

# def timer(func):
#     """Decorator to measure execution time of functions."""
#     def wrapper(*args, **kwargs):
#         start = time.time()
#         result = func(*args, **kwargs)
#         elapsed = time.time() - start
#         print(f"[TIMER] {func.__name__} took {elapsed:.6f} seconds")
#         return result
#     return wrapper

def timer(func):
    "Dummy timer wrapper"
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


@timer
def _save_order_params(X, y, centered, nu_values, student_model, exprs, iteration, times, Qt, Rt, vt, egt):
    # full batch
    u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr = exprs
    with torch.no_grad():
        student_model.eval()
        yhat = student_model(X)
        
        eval_loss = 0.5 * torch.mean((yhat - y)**2).item()

        w = student_model.w()
        v = student_model.v()
        P = X.shape[0]


        centered_lambda_values = lambda_expr(w, centered) / np.sqrt(w.shape[1]) # (P,K)
        # Q = np.matmul(centered_lambda_values.T, centered_lambda_values)/P
        Q = Q_expr(centered_lambda_values, centered_lambda_values) / P
        # R = np.matmul(centered_lambda_values.T, nu_values)/P
        R = R_expr(centered_lambda_values, nu_values) / P
        
        # print("Q:", Q, "R:", R, "T:", _)
        # Q, R, _ = calc_asym_cov(C, F, w, w_, func)
        # print("Asym")
        # print("Q:", Q, "R:", R, "T:", _)

        times.append(iteration)
        Qt.append(Q)
        Rt.append(R)
        vt.append(v)
        egt.append(eval_loss)
        
    student_model.train()
    return


def train_several(student_model, teacher_model, distribution, config, sgd_save_path):
    times = []
    egt = []
    Qt = []
    Rt = []
    vt = []
    P = config["dataset-size"]
    D = config["manifold-dimension"]
    N = config["realworld-dimension"]
    K = config["teacher-hidden"]
    M = config["student-hidden"]

    dstep = 1/N
    max_timestep = config["max-timestep"]*(1/dstep)
    save_step = (np.logspace(0, np.log10(max_timestep), config["sgd-points"])).astype(int)
    save_step = np.unique(save_step)
    save_step = np.append(save_step, -1) # placeholder
    timestep = 0
    # pre defined expr 
    # u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr

    u_expr = oe.contract_expression('pr, ri -> pi', (P, D), (D, N), optimize='auto', use_blas=True)
    lambda_expr = oe.contract_expression('ki, pi -> pk', (K, N), (P, N), optimize='auto', use_blas=True)
    nu_expr = oe.contract_expression('pr, mr -> pm', (P, D), (M, D), optimize='auto', use_blas=True)
    Q_expr = oe.contract_expression('pk, pl -> kl', (P, K), (P, K), optimize='auto', use_blas=True)
    R_expr = oe.contract_expression('pk, pm -> km', (P, K), (P, N), optimize='auto', use_blas=True)
    T_expr = oe.contract_expression('pm, pn -> mn', (P, N), (P, N), optimize='auto', use_blas=True)
    exprs = (u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr)
    # single batch
    if config["feature-function"]=="sign":
        # print("Eval ~ Sign")
        func = np.sign
    elif config["feature-function"]=="tanh":
        # print("Eval ~ tanh")
        func = np.tanh
    elif config["feature-function"]=="relu":
        # print("Eval ~ ReLU")
        func = lambda x: np.maximum(0, x)
    else:
        raise ValueError("Unknown feature function")



    step_index = 0
    N = config["realworld-dimension"]

    # The model's activation function is handled within the StudentNet class.
    # No need to define _act and _dact here.
    if config["distribution"] == "uniform":
        C_batch = np.random.uniform(low=0, high=10, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.uniform(low=0, high=10, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "beta_1":
        C_batch = np.random.beta(a=0.5, b=0.5, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.beta(a=0.5, b=0.5, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "beta_2":
        C_batch = np.random.beta(a=5, b=1, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.beta(a=5, b=1, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "poisson":
        C_batch = np.random.poisson(lam=2, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.poisson(lam=2, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "laplace":
        C_batch = np.random.laplace(loc=0, scale=1, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.laplace(loc=0, scale=1, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "pareto":
        C_batch = np.random.pareto(a=5, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.pareto(a=5, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "lorentz":
        C_batch = np.random.standard_cauchy(size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.standard_cauchy(size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "gaussian_mixture":
        weights = np.array([0.3, 0.7])
        weights /= weights.sum()
        components = np.argmax(np.random.multinomial(1, weights.T, size=(int(max_timestep), config["manifold-dimension"])), axis=-1)
        means = config["means"]
        stds = config["stds"]
        selected_means = means[components, np.arange(config["manifold-dimension"])]
        selected_stds = stds[components, np.arange(config["manifold-dimension"])]
        C_batch = np.random.normal(loc=selected_means, scale=selected_stds)

        components_eval = np.argmax(np.random.multinomial(1, weights.T, size=(config["dataset-size"], config["manifold-dimension"])), axis=-1)
        selected_means_eval = means[components_eval, np.arange(config["manifold-dimension"])]
        selected_stds_eval = stds[components_eval, np.arange(config["manifold-dimension"])]
        C_eval = np.random.normal(loc=selected_means_eval, scale=selected_stds_eval)

    if config["standardization"]:
        C_batch = (C_batch - np.mean(C_batch, axis=0)[np.newaxis, :])/np.std(C_batch, axis=0)[np.newaxis, :]
        C_eval = (C_eval - np.mean(C_eval, axis=0)[np.newaxis, :])/np.std(C_eval, axis=0)[np.newaxis, :]
    # predefined unchanged values, C, U, X, centered
    device = next(student_model.parameters()).device
    C_tensor = torch.from_numpy(C_eval).float().to(device)

    X_eval = teacher_model.X(C_tensor)
    y_eval = teacher_model(C_tensor)
    w_ = teacher_model.w_()
    F = teacher_model.F()
    u = calc_u(u_expr, C_eval, F)
    centered = calc_centered(u, func)
    nu_values = nu_expr(C_eval, w_) / np.sqrt(D)


    # if config["standardization"]:
    #     C_batch = distribution.standardized_sample(int(max_timestep))
    # elif config["hoc-mixture"]:
    #     k_cumulants = config["hoc-mixture"]
    #     C_batch = distribution.sample_w_cumulants_transform(int(max_timestep), k_cumulants)
    # else:
    #     C_batch = distribution.sample(int(max_timestep))

    _save_order_params(X_eval, y_eval, centered, nu_values, student_model, exprs, timestep, times, Qt, Rt, vt, egt)
    print("timestep:" , timestep, "Loss: ", egt[-1], "v: ", vt[-1])


    while timestep < max_timestep:
        # training with online learning (1-batch learning)
        C = C_batch[int(timestep)][np.newaxis, :]  # Ensure C is 2D for batch processing

        device = next(student_model.parameters()).device
        C = torch.Tensor(C).float().to(device)


        X_train = teacher_model.X(torch.Tensor(C).to(device)).cpu().detach().numpy()
        y_train = teacher_model(torch.Tensor(C).to(device)).cpu().detach().numpy()
        outputs = student_model(torch.Tensor(X_train).to(device)).cpu().detach().numpy()


        w = student_model.w() # [2, 1000]
        v = student_model.v().flatten() # [, 2]

        # print("w shape:", w.shape, "v shape:", v.shape)
        # print("X shape:", X.shape)

        lambda_pk = np.einsum("ki, pi -> pk", w, X_train) / np.sqrt(N) # [P, K dimension]
        act = teacher_model.activation_func.val(lambda_pk).numpy() # [P, K dimension]
        dact = teacher_model.activation_func.diff_val(lambda_pk).numpy() # [P, K dimension]
        dact_v = np.einsum("k, pk -> pk", v, dact)
        error = (outputs-y_train)
        #
        grad_v = act * error
        grad_w = np.einsum("pk, pi -> ki", dact_v, X_train) * error
        lr = config["learning-rate"]

        student_model.l1.weight.data = torch.Tensor(student_model.w() - (lr/np.sqrt(N)) * grad_w).to(device)
        student_model.l2.weight.data = torch.Tensor(student_model.v() - (lr/N) * grad_v).to(device)


        timestep += 1

        if int(save_step[step_index]) == int(timestep) or (timestep+1 >= max_timestep):
            _save_order_params(X_eval, y_eval, centered, nu_values, student_model, exprs, timestep, times, Qt, Rt, vt, egt)
            print("timestep:" , timestep, "Loss: ", f"{egt[-1]:.6f}", "v: ", vt[-1])
            step_index +=1


    time_evolution = {"time": np.array(times).squeeze(), "eg": np.array(egt).squeeze(), "Q": np.array(Qt).squeeze(),
                      "R": np.array(Rt).squeeze(), "v": np.array(vt).squeeze()}

    np.save(sgd_save_path, time_evolution)

    return student_model


def run_several(config, sgd_save_path):

    model_dir = f"./model/N={config['realworld-dimension']}"
    gm_dir = f"./distribution/N={config['realworld-dimension']}"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)
        print(f"Make dir: {model_dir}")
    if not os.path.exists(gm_dir):
        os.makedirs(gm_dir, exist_ok=True)
        print(f"Make dir: {gm_dir}")
    teacher_model_path = f"{model_dir}/delta_{config['delta']}_teacher_init.pt"
    student_model_path = f"{model_dir}/delta_{config['delta']}_student_init.pt"

    teacher_gm_path = f"{gm_dir}/delta_{config['delta']}_opt_{config['mixture-option']}_m_{config['mixture-components']}_mu_{config['mixture-alpha']}_sigma_{config['mixture-beta']}.npy"

    if config["mixture"] or config["gaussian-affine"]:
        distribution = GaussianMixture(config['manifold-dimension'], 
                            config["mixture-components"], config["mixture-option"], config["mixture-alpha"], config["mixture-beta"])
        
        if os.path.exists(teacher_gm_path):
            print("GM model load")
            print(teacher_gm_path)
            distribution_dict = np.load(teacher_gm_path, allow_pickle=True)
            distribution_dict = dict(distribution_dict.item())
            distribution.means = distribution_dict["means"]
            distribution.variances = distribution_dict["variances"]
            distribution.weights = distribution_dict["weights"]
            distribution.option = distribution_dict["option"]
        else:
            print("distribution Save")
            distribution_dict = {'means': distribution.means, 'variances': distribution.variances, "weights":distribution.weights, "option":distribution.option}
            np.save(teacher_gm_path, distribution_dict)

        if config["gaussian-affine"]:
            # 1D means
            dim_means = distribution.dim_means()
            dim_variances = distribution.dim_variances()
            distribution = GaussianMixture(config['manifold-dimension'], 1, 1, 10, 10)
            distribution.means = dim_means
            distribution.variances = dim_variances
            
    else:
        distribution = GaussianMixture(config['manifold-dimension'], 1, 1, 10, 10)
        means = np.zeros((1, config['manifold-dimension']))
        variances = np.ones((1, config['manifold-dimension']))
        distribution.means = means
        distribution.variances = variances
        
        
    teacher_model = TeacherNet(config["manifold-dimension"], config["realworld-dimension"], config["teacher-hidden"], 
                                activation=config["activation"], feature_activation=config["feature-function"])
    student_model = StudentNet(config["realworld-dimension"], config["student-hidden"], activation=config["activation"])

    if os.path.exists(teacher_model_path):
        print("Teacher Load from", teacher_model_path)
        teacher_model.load_state_dict(torch.load(teacher_model_path))
    else:
        print("Teacher Save")
        torch.save(teacher_model.state_dict(), teacher_model_path)
    # teacher model freezing
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()

    if os.path.exists(student_model_path):
        print("Student Load from", student_model_path)
        student_model.load_state_dict(torch.load(student_model_path))
    else:
        print("Student Save")
        torch.save(student_model.state_dict(), student_model_path)

    print(student_model.v())

    teacher_model.to(config["device"])
    student_model.to(config["device"])
    student_model = train_several(student_model, teacher_model, distribution, config, sgd_save_path)
    return student_model


def get_T(config):

    model_dir = f"./model/N={config['realworld-dimension']}"
    gm_dir = f"./distribution/N={config['realworld-dimension']}"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)
        print(f"Make dir: {model_dir}")
    if not os.path.exists(gm_dir):
        os.makedirs(gm_dir, exist_ok=True)
        print(f"Make dir: {gm_dir}")
    teacher_model_path = f"{model_dir}/delta_{config['delta']}_teacher_init.pt"
    student_model_path = f"{model_dir}/delta_{config['delta']}_student_init.pt"

    teacher_gm_path = f"{gm_dir}/delta_{config['delta']}_opt_{config['mixture-option']}_m_{config['mixture-components']}_mu_{config['mixture-alpha']}_sigma_{config['mixture-beta']}.npy"

    if config["mixture"] or config["gaussian-affine"]:
        distribution = GaussianMixture(config['manifold-dimension'], 
                            config["mixture-components"], config["mixture-option"], config["mixture-alpha"], config["mixture-beta"])
        
        if os.path.exists(teacher_gm_path):
            print("GM model load")
            print(teacher_gm_path)
            distribution_dict = np.load(teacher_gm_path, allow_pickle=True)
            distribution_dict = dict(distribution_dict.item())
            distribution.means = distribution_dict["means"]
            distribution.variances = distribution_dict["variances"]
            distribution.weights = distribution_dict["weights"]
            distribution.option = distribution_dict["option"]
        else:
            print("distribution Save")
            distribution_dict = {'means': distribution.means, 'variances': distribution.variances, "weights":distribution.weights, "option":distribution.option}
            np.save(teacher_gm_path, distribution_dict)

        if config["gaussian-affine"]:
            # 1D means
            dim_means = distribution.dim_means()
            dim_variances = distribution.dim_variances()
            distribution = GaussianMixture(config['manifold-dimension'], 1, 1, 10, 10)
            distribution.means = dim_means
            distribution.variances = dim_variances
            
    else:
        distribution = GaussianMixture(config['manifold-dimension'], 1, 1, 10, 10)
        means = np.zeros((1, config['manifold-dimension']))
        variances = np.ones((1, config['manifold-dimension']))
        distribution.means = means
        distribution.variances = variances
        
        
    teacher_model = TeacherNet(config["manifold-dimension"], config["realworld-dimension"], config["teacher-hidden"], 
                                activation=config["activation"], feature_activation=config["feature-function"])
    student_model = StudentNet(config["realworld-dimension"], config["student-hidden"], activation=config["activation"])

    if os.path.exists(teacher_model_path):
        print("Teacher Load from", teacher_model_path)
        teacher_model.load_state_dict(torch.load(teacher_model_path))
    else:
        raise ValueError("Teacher model not found")
    # teacher model freezing
    for param in teacher_model.parameters():
        param.requires_grad = False
    teacher_model.eval()

    if os.path.exists(student_model_path):
        print("Student Load from", student_model_path)
        student_model.load_state_dict(torch.load(student_model_path))
    else:
        raise ValueError("Student model not found")

    print(student_model.v())

    teacher_model.to(config["device"])
    student_model.to(config["device"])
    P = config["dataset-size"]
    D = config["manifold-dimension"]
    N = config["realworld-dimension"]
    K = config["teacher-hidden"]
    M = config["student-hidden"]

    dstep = 1/N
    max_timestep = config["max-timestep"]*(1/dstep)
    save_step = (np.logspace(0, np.log10(max_timestep), config["sgd-points"])).astype(int)
    save_step = np.unique(save_step)
    save_step = np.append(save_step, -1) # placeholder
    timestep = 0
    # pre defined expr 
    # u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr

    u_expr = oe.contract_expression('pr, ri -> pi', (P, D), (D, N), optimize='auto', use_blas=True)
    lambda_expr = oe.contract_expression('ki, pi -> pk', (K, N), (P, N), optimize='auto', use_blas=True)
    nu_expr = oe.contract_expression('pr, mr -> pm', (P, D), (M, D), optimize='auto', use_blas=True)
    Q_expr = oe.contract_expression('pk, pl -> kl', (P, K), (P, K), optimize='auto', use_blas=True)
    R_expr = oe.contract_expression('pk, pm -> km', (P, K), (P, N), optimize='auto', use_blas=True)
    T_expr = oe.contract_expression('pm, pn -> mn', (P, N), (P, N), optimize='auto', use_blas=True)
    exprs = (u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr)

    # The model's activation function is handled within the StudentNet class.
    # No need to define _act and _dact here.
    if config["distribution"] == "uniform":
        C_batch = np.random.uniform(low=0, high=10, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.uniform(low=0, high=10, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "beta_1":
        C_batch = np.random.beta(a=0.5, b=0.5, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.beta(a=0.5, b=0.5, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "beta_2":
        C_batch = np.random.beta(a=5, b=1, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.beta(a=5, b=1, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "poisson":
        C_batch = np.random.poisson(lam=2, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.poisson(lam=2, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "laplace":
        C_batch = np.random.laplace(loc=0, scale=1, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.laplace(loc=0, scale=1, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "pareto":
        C_batch = np.random.pareto(a=5, size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.pareto(a=5, size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "lorentz":
        C_batch = np.random.standard_cauchy(size=(int(max_timestep), config["manifold-dimension"]))
        C_eval = np.random.standard_cauchy(size=(config["dataset-size"], config["manifold-dimension"]))
    elif config["distribution"] == "gaussian_mixture":
        weights = np.array([0.3, 0.7])
        weights /= weights.sum()
        components = np.argmax(np.random.multinomial(1, weights.T, size=(int(max_timestep), config["manifold-dimension"])), axis=-1)
        means = config["means"]
        stds = config["stds"]
        selected_means = means[components, np.arange(config["manifold-dimension"])]
        selected_stds = stds[components, np.arange(config["manifold-dimension"])]
        C_batch = np.random.normal(loc=selected_means, scale=selected_stds)

        components_eval = np.argmax(np.random.multinomial(1, weights.T, size=(config["dataset-size"], config["manifold-dimension"])), axis=-1)
        selected_means_eval = means[components_eval, np.arange(config["manifold-dimension"])]
        selected_stds_eval = stds[components_eval, np.arange(config["manifold-dimension"])]
        C_eval = np.random.normal(loc=selected_means_eval, scale=selected_stds_eval)

    if config["standardization"]:
        C_batch = (C_batch - np.mean(C_batch, axis=0)[np.newaxis, :])/np.std(C_batch, axis=0)[np.newaxis, :]
        C_eval = (C_eval - np.mean(C_eval, axis=0)[np.newaxis, :])/np.std(C_eval, axis=0)[np.newaxis, :]
    # predefined unchanged values, C, U, X, centered
    device = next(student_model.parameters()).device
    C_tensor = torch.from_numpy(C_eval).float().to(device)

    X_eval = teacher_model.X(C_tensor)
    w_ = teacher_model.w_()
    nu_values = nu_expr(C_eval, w_) / np.sqrt(D)

    # full batch
    u_expr, lambda_expr, nu_expr, Q_expr, R_expr, T_expr = exprs
    with torch.no_grad():
        student_model.eval()
        P = X_eval.shape[0]
        T = T_expr(nu_values, nu_values) / P

    return T