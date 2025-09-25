import numpy as np
import os
import numpy as np
import torch
import torch.nn as nn
import random
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, SubsetRandomSampler
import matplotlib.pyplot as plt
from utils.model import TeacherNet, StudentNet, Activation
from utils.orderparams import calc_cov, calc_asym_cov
from utils.ode_numerical_mnist import _get_init_order_params_fix_init, ode_with_fix_init

VERBOSE = True

def get_least_loaded_device():
    """Returns the least loaded device: CUDA or CPU."""
    if torch.cuda.is_available():
        num_devices = torch.cuda.device_count()
        memory_available = [torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated(i) 
                            for i in range(num_devices)]
        best_device = memory_available.index(max(memory_available))
        return torch.device(f'cuda:{best_device}')
    return torch.device('cpu')

device = get_least_loaded_device()
device = "cuda:2"
print(f"Using device: {device}")

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")
    

def create_mnist_minibatch_sampler(batch_size=1, num_samples=1000, train=True, seed=42):
    # Set seed for reproducibility
    set_seed(seed)
    
    # Load MNIST dataset
    mnist_dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transforms.ToTensor())
    
    # Calculate mean and std for standardization
    data_loader = DataLoader(mnist_dataset, batch_size=len(mnist_dataset))
    data = next(iter(data_loader))[0]
    mean = data.mean(dim=(0, 2, 3))
    std = data.std(dim=(0, 2, 3))
    
    # Define transform with standardization and flattening
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.Lambda(lambda x: x.view(-1))  # Flatten the image to a 1D tensor
    ])
    
    # Recreate dataset with standardization and flattening
    mnist_dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)
    
    # Modify labels to represent odd (1) or even (0)
    mnist_dataset.targets = 2*(mnist_dataset.targets % 2)-1  # Even digits -> -1, Odd digits -> 1
    # mnist_dataset.targets = (mnist_dataset.targets % 2)  # Even digits -> 0, Odd digits -> 1
    
    
    # Create a random sampler for only `num_samples` samples
    indices = list(range(len(mnist_dataset)))
    np.random.shuffle(indices)
    selected_indices = indices[:num_samples]  # Select first `num_samples` indices after shuffling
    sampler = SubsetRandomSampler(selected_indices)
    
    # Create DataLoader
    data_loader = DataLoader(mnist_dataset, batch_size=batch_size, sampler=sampler)
    
    return data_loader


# Optimizing function for matrix C
def C_optimizer(D, dataset, verbose=False, tag="", load=True):
    C_path = f"./mnist/ic/C_optim_{D}{tag}.npy"
    F_path = f"./mnist/ic/F_{D}{tag}.npy"

    if os.path.exists(C_path) and os.path.exists(F_path) and load:
        # Load previously optimized matrices if they exist
        C_optimized = np.load(C_path, allow_pickle=True)
        F = np.load(F_path, allow_pickle=True)
        loss = None
    else:
        set_seed(42)
        
        # Initialize F matrix with random values
        N = dataset.size()[-1]
        F = torch.randn(D, N, requires_grad=False)  # F is not optimized, so no gradients
        F = F.to(device)
        
        P = len(dataset)
        X = dataset.to(device)
        
        # Initialize matrix C with random values and enable gradients for optimization
        C = torch.randn(P, D, requires_grad=True, device=device)

        # init uij, uii for loss
        C_rand = torch.randn(1000, 500).to(device)
        
        C_mean = torch.mean(C_rand, dim=0, keepdim=True).to(device)
        C_std = torch.std(C_rand, dim=0, keepdim=True).to(device)
        
        C_norm = (C_rand - C_mean) / C_std
        u_rand = torch.matmul(C_norm, F) / torch.sqrt(torch.tensor(F.shape[0], dtype=torch.float32))
        init_uij = torch.matmul(u_rand.t(), u_rand) / u_rand.size(0)

        # Instantiate the model without F, as F is provided as input during forward pass
        model = WrapperModel(D).to(device)
        
        loss_fn = nn.L1Loss()
 
        lbfgs_optimizer = torch.optim.LBFGS([C], lr=1,
                                       max_iter=10000,
                                       max_eval=10000,
                                       history_size=100,
                                       tolerance_grad=1.0 * np.finfo(float).eps,
                                       tolerance_change=1.0 * np.finfo(float).eps,
                                       line_search_fn="strong_wolfe",
                                      )

        def closure():
            # Forward pass using C and F
            lbfgs_optimizer.zero_grad()
            
            outputs = model(C, F)
            targets = X
        
            loss_diff = loss_fn(model.nonlinear(outputs), targets)

            u = model.nonlinear(outputs)
            u_ij = torch.matmul(u.t(), u) / u.size(0)
            
            loss_u = loss_fn(u_ij.to(device), init_uij.to(device))
            
            # The loss is calculated using covariance terms
            loss = loss_diff + loss_u

            loss.backward()
            return loss

        for i in range(1000):
            loss = lbfgs_optimizer.step(closure)
        
            if i % 100 == 0 and verbose:
                print(f"LBFGS Iteration {i}, Loss: {loss.item()}")

        # Move C back to CPU for further use if necessary
        C_optimized = C.detach().cpu()
        F = F.detach().cpu()
        np.save(C_path, C_optimized)
        np.save(F_path, F)
    return C_optimized, F


def calc_sample_cov(C, F, w, w_, a, b, c, func):
    """
    Calculates sample covariance matrices for cent_lambda and nu.
    """
    P, D, N = C.shape[0], C.shape[-1], w.T.shape[0]
    u = np.einsum('pr, ri -> pi', C, F) / np.sqrt(D)
    centered_lambda_values = np.einsum('ki, pi -> pk', w, (func(u)-a)) / np.sqrt(N)
    nu_values = np.einsum('pr, mr -> pm', C, w_) / np.sqrt(D)
    
    Q = np.einsum('pk, pl -> kl', centered_lambda_values, centered_lambda_values) / P
    R = np.einsum('pk, pm -> km', centered_lambda_values, nu_values) / P
    T = np.einsum('pm, pn -> mn', nu_values, nu_values) / P  # constant under evolution
    return Q, R, T

def calc_abc(func, C_input, F):
    """
    Calculates a, b, c parameters for the activation function.
    """
    u_samples = C_input @ F / np.sqrt(len(F))
    return np.mean(func(u_samples)), np.mean(u_samples * func(u_samples)), np.mean(func(u_samples) * func(u_samples))


def _dgdx_hardtanh(x):
    """Derivative of HardTanh activation."""
    return np.logical_and(x >= -1, x <= 1).astype(float)

def _hardtanh(x):
    """HardTanh activation function."""
    return np.clip(x, -1, 1)


def _save_order_params(C_samples, student_model, teacher_model, iteration, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config):
    """
    Save order parameters and compute evaluation loss.
    """
    with torch.no_grad():
        student_model.eval()
        func = lambda x: np.clip(x, -1, 1)

        selected_index = np.random.choice(len(C_samples), config["dataset-size"])
        C = C_samples[selected_index]
        C_input = (C - np.mean(C, axis=0)[np.newaxis, :]) / np.std(C, axis=0)[np.newaxis, :]
        
        X = teacher_model.X(torch.Tensor(C_input).to(device)).cpu().detach().numpy()
        y = teacher_model(torch.Tensor(C_input).to(device)).cpu().detach().numpy()
        yhat = student_model(torch.Tensor(X).to(device)).cpu().detach().numpy()
        eval_loss = np.mean(np.power(yhat - y, 2)) / 2
        egt.append(eval_loss)


        w = student_model.w()
        w_ = teacher_model.w_()
        F = teacher_model.F()
        v = student_model.v()
        mnist_a, mnist_b, mnist_c = calc_abc(func, C_input, F)
        Q, R, _ = calc_sample_cov(C_input, F, w, w_, 
                                  mnist_a, mnist_b, mnist_c, func)   

        times.append(iteration)
        Qt.append(Q)
        Rt.append(R)
        vt.append(v)

    student_model.train()
    return



def save_teacher_model(config, F, C_train_loader, verbose=False, num_epochs=1000, save_tag="", load=True):
    """
    Save or load teacher model and train it if necessary.
    """
    D = config["manifold-dimension"]
    teacher_model_path = f"./mnist/teacher/teacher_mnist_D_{D}_init{save_tag}.pt"
    teacher_model = TeacherNet(D, config["realworld-dimension"], config["teacher-hidden"],
                               activation=config["activation"], feature_activation=config["feature-function"])
    
    if os.path.exists(teacher_model_path) and load:
        teacher_model.load_state_dict(torch.load(teacher_model_path))
    else:
        teacher_model.l0.weight.data = torch.tensor(F).T
        for param in teacher_model.parameters():
            param.requires_grad = True
        
        # Training settings
        inputs = torch.randn(10000, 500)
        init_nu = inputs @ teacher_model.l1.weight.data.T / D**0.5
        nu_var, nu_cov = get_averaged_covariance_matrix(init_nu)
        optimizer = torch.optim.LBFGS(teacher_model.parameters(), lr=1, max_iter=int(1e8), max_eval=int(1e8),
                                      history_size=int(1e5), tolerance_grad=1e-15, tolerance_change=1e-15,
                                      line_search_fn="strong_wolfe")
        l1loss = nn.L1Loss()
        
        # Training loop
        teacher_model.to(device)
        best_loss = float('inf')

        def closure():
            optimizer.zero_grad()
            total_loss = 0
            for inputs, labels in C_train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = teacher_model(inputs)
                loss_diff = l1loss(outputs.squeeze(), labels.float())
                current_nu = inputs @ teacher_model.l1.weight.data.T / D**0.5
                curr_nu_var, curr_nu_cov = get_averaged_covariance_matrix(current_nu)
                loss_var = torch.abs(curr_nu_var - nu_var)
                loss_cov = torch.abs(curr_nu_cov - nu_cov)
                total_loss = loss_diff + loss_var + loss_cov
                total_loss.backward()
            return total_loss

        for epoch in range(num_epochs):
            loss = optimizer.step(closure)
            if loss < best_loss:
                best_loss = loss
                torch.save(teacher_model.state_dict(), teacher_model_path)
            if verbose and (epoch+1) % 1 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}, Best Loss: {best_loss:.6f}')

        # Freeze weights after training
        for param in teacher_model.parameters():
            param.requires_grad = False

    return teacher_model



def train(C_samples, student_model, teacher_model, config, gen_loss_path,  max_timestep = 10000, checkpoint_steps=200):
    """
    Train the student model using the teacher model and save time evolution of order parameters.
    """
    student_model.to(device)
    teacher_model.to(device)
    
    # Initialize storage for parameters and losses
    times, egt, Qt, Qasymt, Rasymt, Rt, vt = [], [], [], [], [], [], []
    save_steps = np.append(np.unique(np.logspace(0, np.log10(max_timestep), checkpoint_steps).astype(int)), -1)
    step_index, timestep = 0, 0
    _save_order_params(C_samples, student_model, teacher_model, timestep, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config)

    # Preprocess data
    selected_index = np.random.choice(len(C_samples), max_timestep)
    C = C_samples[selected_index]
    C_norm = (C - np.mean(C, axis=0)[np.newaxis, :]) / np.std(C, axis=0)[np.newaxis, :]
    
    # Initialize order parameters
    
    print("Initial QR:", Qt[-1], Rt[-1])
    print('Initial evaluation loss: ', egt[-1])

    # Training loop
    activation_fn = _hardtanh
    dactivation_fn = _dgdx_hardtanh
    N = config["realworld-dimension"]
    
    while timestep < max_timestep:
        # Get the current sample
        current_sample = C_norm[timestep, :]
        C_input = torch.Tensor(current_sample[np.newaxis, :]).to(device)
        
        # Forward pass: get teacher outputs
        X = teacher_model.X(C_input).cpu().detach().numpy()
        y = teacher_model(C_input).cpu().detach().numpy()
        outputs = student_model(torch.Tensor(X).to(device)).cpu().detach().numpy()

        # Get student model parameters
        w = student_model.w()
        v = student_model.v().flatten()

        # Compute activations and gradients
        lambda_pk = np.einsum("ki, pi -> pk", w, X) / np.sqrt(N)
        act = activation_fn(lambda_pk)
        dact = dactivation_fn(lambda_pk)
        dact_v = np.einsum("k, pk -> pk", v, dact)
        error = outputs - y
        grad_v = act * error
        grad_w = np.einsum("pk, pi -> ki", dact_v, X) * error

        # Update student model weights
        lr = config["learning-rate"]
        student_model.l1.weight.data = torch.Tensor(student_model.w() - (lr / np.sqrt(N)) * grad_w).to(device)
        student_model.l2.weight.data = torch.Tensor(student_model.v() - (lr / N) * grad_v).to(device)

        timestep += 1

        # Save order parameters at checkpoints
        if int(save_steps[step_index]) == int(timestep) and checkpoint_steps:
            _save_order_params(C_samples, student_model, teacher_model, timestep, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config)
            print(f"Timestep: {timestep}, Loss: {egt[-1]}")
            step_index += 1
        
        if (timestep + 1 >= max_timestep):
            _save_order_params(C_samples, student_model, teacher_model, timestep, times, egt, Qt, Qasymt, Rt, Rasymt, vt, config)
            print(f"Timestep: {timestep}, Loss: {egt[-1]}")

    # Save the time evolution of parameters
    time_evolution = {
        "time": np.array(times).squeeze(), "eg": np.array(egt).squeeze(),
        "Q": np.array(Qt).squeeze(), "R": np.array(Rt).squeeze(),
        "v": np.array(vt).squeeze(), "Q_asym": np.array(Qasymt).squeeze(),
        "R_asym": np.array(Rasymt).squeeze()
    }
    np.save(gen_loss_path, time_evolution)

    return student_model



def save_ode_with_fix(config, teacher_net, student_net, a, b, c, Q, R, T, ode_path="",  max_timestep = 10000
):
    """
    Save the result of ODE evolution with fixed initialization.
    """
    steps = max_timestep
    dt = 1 / config["realworld-dimension"]
    eta = config["learning-rate"]

    # Define the save directory for ODE results
    if os.path.exists(ode_path):
        print(f"ODE results already exist at {ode_path}")
        return

    # Evolve using the ODE
    Qt, Rt, vt, egt = ode_with_fix_init(
        teacher_net, student_net, a, b, c, Q, R, T, eta=eta, dt=dt, steps=steps
    )

    # Store the ODE results
    ode_results = {
        "time": np.arange(steps),
        "Q": Qt,
        "R": Rt,
        "v": vt,
        "eg": egt
    }

    # Save results
    np.save(ode_path, ode_results)
    print(f"ODE results saved to {ode_path}")
