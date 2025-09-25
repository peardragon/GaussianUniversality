import numpy as np
from scipy.stats import multivariate_normal
import pandas as pd
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

def kl_divergence_gmm_vs_gaussian(means, stds, weights, n_samples=10000):
    # Generate samples from the GMM, https://www.princeton.edu/~kulkarni/Papers/Journals/j068_2009_WangKulVer_TransIT.pdf (4)
    gmm_samples = np.concatenate([
        np.random.normal(loc=means[i], scale=stds[i], size=int(n_samples * weights[i]))
        for i in range(len(means))
    ])

    # Calculate log likelihoods, log P(x), x ~ GMM
    gmm_log_likelihood = np.log(np.sum([
        weights[i] * multivariate_normal.pdf(gmm_samples, mean=means[i], cov=stds[i]**2)
        for i in range(len(means))
    ], axis=0))

    # Calculate log likelihoods, log Q(x), x ~ N(0,1)
    gaussian_log_likelihood = multivariate_normal.logpdf(gmm_samples, mean=0, cov=1)

    # Compute KL divergence
    kl_divergence = np.mean(gmm_log_likelihood - gaussian_log_likelihood)

    return kl_divergence

def kl_divergence_gmm_samples(gmm_samples):

    # Calculate log likelihoods, log P(x), x ~ GMM
    gmm_log_likelihood = np.log(np.sum([
        weights[i] * multivariate_normal.pdf(gmm_samples, mean=means[i], cov=stds[i]**2)
        for i in range(len(means))
    ], axis=0))

    # Calculate log likelihoods, log Q(x), x ~ N(0,1)
    gaussian_log_likelihood = multivariate_normal.logpdf(gmm_samples, mean=0, cov=1)

    # Compute KL divergence
    kl_divergence = np.mean(gmm_log_likelihood - gaussian_log_likelihood)

    return kl_divergence
    

def kl(config):
    mixture_path = f"./teacher/model/{config['D']}D_{config['N']}N_{config['K']}K_{config['m']}m_sigmoidalg_sgnf-{config['tag']}-{config['mixture_tag']}.npy"
    mixture_dict = np.load(mixture_path, allow_pickle=True)
    mixture_dict = dict(mixture_dict.item())
    kl_divs = []
    for p in range(mixture_dict["mu"].shape[-1]):
        means = mixture_dict["mu"][:, p]
        stds = mixture_dict["sigma"][:, p]
        weights = mixture_dict["weights"][:, p]
        kl_div = kl_divergence_gmm_vs_gaussian(means, stds, weights)
        kl_divs.append(kl_div)
    return np.mean(kl_divs), np.std(kl_divs)

def kl_origin(config):
    mixture_path = f"./teacher/model/{config['D']}D_{config['N']}N_{config['K']}K_{config['m']}m_sigmoidalg_sgnf-{config['tag']}-{config['mixture_tag']}.npy"
    mixture_dict = np.load(mixture_path, allow_pickle=True)
    mixture_dict = dict(mixture_dict.item())
    kl_divs = []
    for p in range(mixture_dict["mu"].shape[-1]):
        means = mixture_dict["mu"][:, p]*0
        stds = mixture_dict["sigma"][:, p]*0+1
        weights = mixture_dict["weights"][:, p]
        kl_div = kl_divergence_gmm_vs_gaussian(means, stds, weights)
        kl_divs.append(kl_div)
    return np.mean(kl_divs)

def get_kl_df(config):
    total_kl = {}
    total_kl["0_0"] = kl_origin(config) # baseline,
    for idx in tqdm(config['mixture_tag-list']):
        config['mixture_tag'] = idx
        for m in config["mixture_component-list"]:
            config['m'] = m
            total_kl[f"{idx}_{m}"] = kl(config)
    total_kl_df = pd.DataFrame(total_kl, index=["kl"])
    return total_kl_df



def load_sgd_data(config):
    results_dict = {}
    D, N, K, m, mixture_tag = config["D"], config["N"], config["K"], config["m"], config["mixture_tag"]
    for save_tag in config["tag-list"]:
        save_dir = f"./gen_loss/{D}D_{N}N_{K}K_{m}m_sigmoidalg_sgnf-{save_tag}-{mixture_tag}.npy"
        if os.path.exists(save_dir):
            print(save_dir, " exist")
            data_dict = np.load(save_dir, allow_pickle=True)
            data_dict = dict(data_dict.item())
            for name in ["time", "eg"]:
                col = f"{name}"
                if col not in results_dict.keys():
                    results_dict[col] = data_dict[name]
                else:
                    results_dict[col] += data_dict[name]
            for name in ["Q", "R", "Q_asym", "R_asym"]:
                I, J = data_dict[name][0].shape
                for i in np.arange(I):
                    for j in np.arange(J):
                        col = f"{name}{i}{j}"
                        if col not in results_dict.keys():
                            results_dict[col] =  data_dict[name][:,i,j]
                        else:
                            results_dict[col] += data_dict[name][:,i,j]
            for name in ["v"]:
                I = data_dict[name][0].shape[0]
                for i in np.arange(I):
                    col = f"{name}{i}"
                    if col not in results_dict.keys():
                        results_dict[col] =  data_dict[name][:,i]
                    else:
                        results_dict[col] += data_dict[name][:,i]
        else:
            continue
    for key in results_dict.keys():
        results_dict[key] = results_dict[key]/len(config["tag-list"])

    df = pd.DataFrame(results_dict)

    column_names = [
        "time", "eg", "Q(0, 0)_num", "Q(0, 1)_num", "Q(1, 0)_num", "Q(1, 1)_num", "R(0, 0)_num", "R(0, 1)_num", "R(1, 0)_num",
        "R(1, 1)_num", "Q(0, 0)", "Q(0, 1)", "Q(1, 0)", "Q(1, 1)", "R(0, 0)", "R(0, 1)", "R(1, 0)",
        "R(1, 1)", "v(0)", "v(1)",
    ]
    df.columns = column_names
    return df


def load_sgd_data_origin(config):
    results_dict = {}
    D, N, K, m, mixture_tag = config["D"], config["N"], config["K"], config["m"], config["mixture_tag"]
    for save_tag in config["tag-list"]:
        save_dir = f"./gen_loss/{D}D_{N}N_{K}K_1m_sigmoidalg_sgnf-origin-{save_tag}-{0}.npy"
        if os.path.exists(save_dir):
            print(save_dir, " exist")
            data_dict = np.load(save_dir, allow_pickle=True)
            data_dict = dict(data_dict.item())
            for name in ["time", "eg"]:
                col = f"{name}"
                if col not in results_dict.keys():
                    results_dict[col] = data_dict[name]
                else:
                    results_dict[col] += data_dict[name]
            for name in ["Q", "R", "Q_asym", "R_asym"]:
                I, J = data_dict[name][0].shape
                for i in np.arange(I):
                    for j in np.arange(J):
                        col = f"{name}{i}{j}"
                        if col not in results_dict.keys():
                            results_dict[col] =  data_dict[name][:,i,j]
                        else:
                            results_dict[col] += data_dict[name][:,i,j]
            for name in ["v"]:
                I = data_dict[name][0].shape[0]
                for i in np.arange(I):
                    col = f"{name}{i}"
                    if col not in results_dict.keys():
                        results_dict[col] =  data_dict[name][:,i]
                    else:
                        results_dict[col] += data_dict[name][:,i]
        else:
            print(save_dir, " X")
            return
    for key in results_dict.keys():
        results_dict[key] = results_dict[key]/len(config["tag-list"])

    df = pd.DataFrame(results_dict)

    column_names = [
        "time", "eg", "Q(0, 0)_num", "Q(0, 1)_num", "Q(1, 0)_num", "Q(1, 1)_num", "R(0, 0)_num", "R(0, 1)_num", "R(1, 0)_num",
        "R(1, 1)_num", "Q(0, 0)", "Q(0, 1)", "Q(1, 0)", "Q(1, 1)", "R(0, 0)", "R(0, 1)", "R(1, 0)",
        "R(1, 1)", "v(0)", "v(1)",
    ]
    df.columns = column_names
    return df


def load_ode_data(config):
    ode_results_dict = {}
    D, N, M, m, mixture_tag = config["D"], config["N"], config["M"], config["m"], config["mixture_tag"]
    save_dir = f"./ode_results/{D}D_{N}N_{M}M_{m}m-origin-ode-{config['tag']}-{config['steps']}.npy"
    if os.path.exists(save_dir):
        data_dict = np.load(save_dir, allow_pickle=True)
        data_dict = dict(data_dict.item())
        for name in ["time", "eg"]:
            col = f"{name}"
            if col not in ode_results_dict.keys():
                ode_results_dict[col] = data_dict[name]
            else:
                ode_results_dict[col] += data_dict[name]
        for name in ["Q", "R"]:
            I, J = data_dict[name][0].shape
            for i in np.arange(I):
                for j in np.arange(J):
                    col = f"{name}{i}{j}"
                    if col not in ode_results_dict.keys():
                        ode_results_dict[col] = data_dict[name][:,i,j]
                    else:
                        ode_results_dict[col] += data_dict[name][:,i,j]
        for name in ["v"]:
            I = data_dict[name][0].shape[0]
            for i in np.arange(I):
                col = f"{name}{i}"
                if col not in ode_results_dict.keys():
                    ode_results_dict[col] =  data_dict[name][:,i]
                else:
                    ode_results_dict[col] += data_dict[name][:,i]
        else:
            pass
    df = pd.DataFrame(ode_results_dict)
    column_names = [
        "time", "eg",  "Q(0, 0)", "Q(0, 1)", "Q(1, 0)", "Q(1, 1)", "R(0, 0)", "R(0, 1)", "R(1, 0)",
        "R(1, 1)", "v(0)", "v(1)",
    ]
    df.columns = column_names
    return df


def calc_mse(df, df_origin):
    column_names = [
        "eg",  "Q(0, 0)", "Q(0, 1)", "Q(1, 0)", "Q(1, 1)", "R(0, 0)", "R(0, 1)", "R(1, 0)",
        "R(1, 1)", "v(0)", "v(1)",
    ]
    times = df.iloc[:-1]["time"]
    diff = df[df["time"].isin(times)].reset_index()-df_origin[df_origin["time"].isin(times)].reset_index()
    mse = (diff**2)[column_names].mean()
    return mse


def _get_kl_mse_data(config):

    origin_df = load_sgd_data_origin(config)
    ode_df = load_ode_data(config)
    bench_mse = calc_mse(origin_df, ode_df)

    kl_df = get_kl_df(config)
    mse_dict = { col:0 for col in kl_df.columns}
    mse_dict["0_0"] = bench_mse
    for mixture_tag in tqdm(config["mixture_tag-list"]):
        for mixture_component in config["mixture_component-list"]:
            config["mixture_tag"] = mixture_tag
            config["m"] = mixture_component
            df = load_sgd_data(config)
            mse_dict[f"{mixture_tag}_{mixture_component}"] = calc_mse(df, ode_df)
    mse_df = pd.DataFrame(mse_dict)
    total_df = pd.concat([kl_df, mse_df])
    return total_df




def _get_kl_mse_std(mean_df, config):

    origin_df = load_sgd_data_origin(config)
    ode_df = load_ode_data(config)
    bench_mse = calc_mse(origin_df, ode_df)
    kl_df = get_kl_df(config)

    mse_dict = { col:0 for col in kl_df.columns}
    mse_dict["0_0"] = bench_mse
    for mixture_tag in tqdm(config["mixture_tag-list"]):
        for mixture_component in config["mixture_component-list"]:
            config["mixture_tag"] = mixture_tag
            config["m"] = mixture_component
            df = load_sgd_data(config)
            mse_dict[f"{mixture_tag}_{mixture_component}"] = calc_mse(df, ode_df)
    mse_df = pd.DataFrame(mse_dict)
    total_df = pd.concat([kl_df, mse_df])
    return total_df


def plotting(df):
    df.set_index('time')['eg'].plot(logx=True)
    df.set_index('time')[["Q(0, 0)", "Q(0, 1)", "Q(1, 1)", "Q(1, 1)"]].plot(logx=True)
    df.set_index('time')[["R(0, 0)", "R(0, 1)", "R(1, 0)", "R(1, 1)"]].plot(logx=True)
    df.set_index('time')[["v(0)", "v(1)"]].plot(logx=True)
    plt.show()