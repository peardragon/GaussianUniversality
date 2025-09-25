import torch
import os
import numpy as np
import scipy
from utils.model import StudentNet, mse_loss, TeacherNet, StudentNet_numpy, TeacherNet_numpy
from torch.utils.data import TensorDataset, DataLoader
from utils.gaussian_mixture import GaussianMixture
from utils.orderparams import calc_cov, calc_asym_cov
from opt_einsum import contract

device = "cuda" if torch.cuda.is_available() else "cpu"

def _dgdx_erf(x):
    return np.exp(-0.5*np.power(x,2))*(np.sqrt(2/np.pi))

def _erf(x):
    return scipy.special.erf(x*(1/np.sqrt(2)))

def _dgdx_relu(x):
    return (x > 0).astype(float)

def _relu(x):
    return np.maximum(0, x)



def _save_order_params(student_model, teacher_model, iteration, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config, gm=None):
    # full batch
    with torch.no_grad():
        student_model.eval()
        if config["feature-function"]=="sgn":
            print("Eval ~ Sign")
            func = lambda x:np.sign(x)
        else:
            func = lambda x: np.maximum(0, x)


        if config["mixture"]:
            C = gm.sample(config["dataset-size"])
            if config["sample norm"]:
                print("Eval ~ Sample Norm mixture")
                C = gm.standardized_sample(config["dataset-size"])
        else:
            print("Eval ~ Gaussian")
            C = np.random.normal(0,1,(config["dataset-size"], config["manifold-dimension"])) # P * D
        C_input = C
        X = teacher_model.X(torch.Tensor(C_input).to(device)).cpu().detach().numpy()
        y = teacher_model(torch.Tensor(C_input).to(device)).cpu().detach().numpy()
        yhat = student_model(torch.Tensor(X).to(device)).cpu().detach().numpy()
        eval_loss = (np.mean(np.power(yhat-y, 2))*(1/2))

        egt.append(eval_loss)

        w = student_model.w()
        w_ = teacher_model.w_()
        F = teacher_model.F()
        Q, R, _ = calc_cov(C, F, w, w_, func)
        v = student_model.v()
        Q_asym, R_asym, _ = calc_asym_cov(C, F, w, w_, func)

        times.append(iteration)
        Qt.append(Q)
        Qasymt.append(Q_asym)
        Rt.append(R)
        Rasymt.append(R_asym)
        vt.append(v)
    student_model.train()
    return


def train_several(student_model, teacher_model, config, gm, sample_num):
    times = []
    egt = []
    Qt = []
    Qasymt = []
    Rasymt = []
    Rt = []
    vt = []
    dstep = 1/config["realworld-dimension"]
    max_timestep = config["max-timestep"]*(1/dstep)
    save_step = (np.logspace(0, np.log10(max_timestep), 200)).astype(int)
    save_step = np.unique(save_step)
    save_step = np.append(save_step, -1)
    timestep = 0
    ## __init__
    tag = config["tag"]
    mixture_tag = config["mixture-tag"]
    gm_tag = config["mixture-random-tag"]
    # NUM_LOGPOINTS = 200

    mean_loss = []
    # single batch
    step_index = 0
    N = config["realworld-dimension"]
    D = config["manifold-dimension"]
    m = config["number-of-components"]
    K = config["teacher-hidden"]
    g_s = config["student-activation"]
    f = config["feature-function"]

    student_model.to(device)
    teacher_model.to(device)
    _save_order_params(student_model, teacher_model, timestep, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config, gm)
    print('Initial eval loss: ',  egt[-1])

    if g_s == "erf":
        print("activation:", g_s)
        _act = lambda x: _erf(x)
        _dact = lambda x: _dgdx_erf(x)
    else:
        print("activation:", g_s)
        _act = lambda x: _relu(x)
        _dact = lambda x: _dgdx_relu(x) 

    while timestep < max_timestep:

        if config["mixture"]:
            C = gm.sample(1)
            if config["sample norm"]:
                C = gm.standardized_sample(1)
        else:
            C = np.random.normal(0,1,(1, D))

        C = torch.Tensor(C).to(device)

        X = teacher_model.X(torch.Tensor(C).to(device)).cpu().detach().numpy()
        y = teacher_model(torch.Tensor(C).to(device)).cpu().detach().numpy()
        outputs = student_model(torch.Tensor(X).to(device)).cpu().detach().numpy()


        w = student_model.w() # [2, 1000]
        v = student_model.v().flatten() # [, 2]

        lambda_pk = np.einsum("ki, pi -> pk", w, X) / np.sqrt(N) # [P, K dimension]
        act = _act(lambda_pk)
        dact = _dact(lambda_pk)
        dact_v = np.einsum("k, pk -> pk", v, dact)
        error = (outputs-y)
        #
        grad_v = act * error
        grad_w = np.einsum("pk, pi -> ki", dact_v, X) * error

        lr = config["learning-rate"]

        student_model.l1.weight.data = torch.Tensor(student_model.w() - (lr/np.sqrt(N)) * grad_w).to(device)
        student_model.l2.weight.data = torch.Tensor(student_model.v() - (lr/N) * grad_v).to(device)


        timestep += 1


        if int(save_step[step_index]) == int(timestep) or (timestep+1 >= max_timestep):

            _save_order_params(student_model, teacher_model, timestep, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config, gm)
            print("timestep:" , timestep, "Loss: ", egt[-1])

            step_index +=1

    time_evolution = {"time": np.array(times).squeeze(), "eg": np.array(egt).squeeze(), "Q": np.array(Qt).squeeze(),
                      "R": np.array(Rt).squeeze(), "v": np.array(vt).squeeze(), "Q_asym": np.array(Qasymt).squeeze(),
                      "R_asym": np.array(Rasymt).squeeze()}

    np.save(f"./gen_loss/{D}D_{N}N_{K}K_{m}m_{g_s}g_{f}f{mixture_tag}-{tag}-{gm_tag}-{sample_num}.npy", time_evolution)

    return student_model
    
def run_several(config, sample_num):

    (D, N, M, K, m, tag) = (config["manifold-dimension"],
                            config["realworld-dimension"],
                            config["teacher-hidden"],
                            config['student-hidden'],
                            config["number-of-components"],
                            config['tag'])
    g_t = config["teacher-activation"]
    g_s = config["student-activation"]
    f = config["feature-function"]
    mixture_tag = config["mixture-tag"]
    gmtag = config["mixture-random-tag"]

    teacher_init_path = f"./teacher/model/{D}D_{N}N_{M}M_1m_{g_s}g_{f}f-origin-{tag}.pt"
    student_init_path = f"./student/model/ckpt/{D}D_{N}N_{K}K_1m_{g_s}g_{f}f-origin-{tag}/{D}D_{N}N_{K}K_1m_{g_s}g_{f}f-origin-{tag}-init.pt"
    #########################################################

    teacher_gm_path = f"./teacher/model/{D}D_{N}N_{K}K_{m}m_{g_s}g_{f}f{mixture_tag}-{tag}-{gmtag}.npy"
    student_model_path = f"./student/model/{D}D_{N}N_{K}K_{m}m_{g_s}g_{f}f{mixture_tag}-{tag}-{gmtag}-{sample_num}.pt"

    #########################################################

    gm = GaussianMixture(D,config["number-of-components"], config["mixture-option"], config["mixture-mu-range"])
    if config["mixture"]:
        if os.path.exists(teacher_gm_path):
            print("GM model load")
            print(teacher_gm_path)
            gm_dict = np.load(teacher_gm_path, allow_pickle=True)
            gm_dict = dict(gm_dict.item())
            gm.means = gm_dict["mu"]
            gm.stds = gm_dict["sigma"]
            gm.weights = gm_dict["weights"]
            gm.option = gm_dict["option"]
        else:
            print("GM Save")
            gm_dict = {'mu': gm.means, 'sigma': gm.stds, "weights":gm.weights, "option":gm.option}
            np.save(teacher_gm_path, gm_dict)

    teacher_model = TeacherNet(D, N, M, activation=g_t)
    student_model = StudentNet(N, K, activation=g_s)
    if os.path.exists(teacher_init_path):
        print("Teacher Load")
        teacher_model.load_state_dict(torch.load(teacher_init_path))
    else:
        print("Teacher Save")
        torch.save(teacher_model.state_dict(), teacher_init_path)


    if os.path.exists(student_init_path):
        print("Student Load")
        student_model.load_state_dict(torch.load(student_init_path))
    else:
        print("Student Save")
        os.makedirs(f"./student/model/ckpt/{D}D_{N}N_{K}K_1m_{g_s}g_{f}f-origin-{tag}")
        torch.save(student_model.state_dict(), student_init_path)

    student_model = train_several(student_model, teacher_model, config, gm, sample_num)
    torch.save(student_model.state_dict(), student_model_path)
    return student_model
