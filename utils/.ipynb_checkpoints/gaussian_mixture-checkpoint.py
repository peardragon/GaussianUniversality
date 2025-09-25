import numpy as np
import plotly.graph_objects as go
from scipy.stats import multivariate_normal

DEFAULT = 0
SMALL_MU_RANGE = 1
SMALL_MU_STD_1 = 2
CUSTOM_MU = 3

class GaussianMixture:
    # np.random.seed(42)

    def __init__(self, D, Nm, option=DEFAULT, mu_range=None):
        self.D = D
        self.Nm = Nm
        self.epsilon = 1e-6
        self.option = option
        if option == DEFAULT:
            self.means = np.random.uniform(-10, 10, size=(Nm, D))
        elif option == CUSTOM_MU:
            self.means = np.random.uniform(-mu_range, mu_range, size=(Nm, D))
        else:
            self.means = np.random.uniform(-1, 1, size=(Nm, D))
        if option == SMALL_MU_STD_1 or option == CUSTOM_MU:
            self.stds = np.ones((Nm, D))
        else:
            self.stds = np.random.uniform(self.epsilon, 10, size=(Nm, D))
        self.weights = np.random.rand(Nm, D)
        self.weights /= self.weights.sum(0)

    # def sample(self, P):
    #     # P(X = x) = Σ [P(X = x | Component = Ci) * P(Component = Ci)]
    #     samples = np.empty((P, self.D))
    #     for i in range(P):
    #         components = [np.random.choice(self.Nm, p=self.weights[:, d]) for d in range(self.D)]
    #         selected_means = np.array([self.means[component, i] for i, component in enumerate(components)])
    #         selected_stds = np.array([self.stds[component, i] for i, component in enumerate(components)])
    #
    #         sample = np.random.normal(loc=selected_means, scale=selected_stds)
    #         samples[i] = sample
    #     return samples

    def sample(self, P):
        rng = np.random.default_rng()
        components = np.argmax(rng.multinomial(1, self.weights.T.tolist(), size=(P, self.D)), axis=-1)
        selected_means = self.means[components, np.arange(self.D)]
        selected_stds = self.stds[components, np.arange(self.D)]

        samples = np.random.normal(loc=selected_means, scale=selected_stds)
        return samples

    def standardized_sample(self, P):
        # calculate gm_mean, gm_std in mathematical manner.
        rng = np.random.default_rng()
        components = np.argmax(rng.multinomial(1, self.weights.T.tolist(), size=(P, self.D)), axis=-1)
        selected_means = self.means[components, np.arange(self.D)]
        selected_stds = self.stds[components, np.arange(self.D)]
        # similarly with simple sampling, but in final use Z-normalization (standardization)
        gm_mean = np.sum(self.means * self.weights, axis=0)
        gm_std = np.sqrt(np.sum(self.weights * (self.means**2+self.stds**2), axis=0)-np.sum(self.means * self.weights, axis=0)**2)

        samples = np.random.normal(loc=selected_means, scale=selected_stds)
        # print(gm_mean, gm_std)
        # print(np.mean(samples, axis=0), np.std(samples, axis=0)) , two values are different but same in n\to infty limit.
        Z = (samples - gm_mean)/gm_std
        return Z

    # E(ax+b) = aE(x)+b
    def std_means(self):
        gm_mean = np.sum(self.means * self.weights, axis=0)
        std_means = self.means - gm_mean
        return std_means

    # V(ax+b) = a^2 V(x)
    def std_stds(self):
        gm_var = (np.sum(self.weights * (self.means**2+self.stds**2), axis=0)-np.sum(self.means * self.weights, axis=0)**2)
        var = self.stds**2
        std_vars = var/(gm_var)
        return np.sqrt(std_vars)

    def pdf(self, x, component):
        mean = self.means[component]
        std = self.stds[component]
        return (1 / np.sqrt(2 * np.pi * std)) * np.exp(-(x - mean)**2 / (2 * std))


    def visualize_2d(self):
        if self.D != 2:
            raise ValueError("Visualization method only supports 2D data.")

        covs = [np.diag(self.stds[i]) for i in range(self.Nm)]
        cov_ele = np.array([np.diag(cov) for cov in covs])
        x_max, y_max = np.max(np.array([np.max(self.means - 3 * cov_ele, 0), np.max(self.means + 3 * cov_ele, 0)]),
                              0).astype(int)
        x_min, y_min = np.min(np.array([np.min(self.means - 3 * cov_ele, 0), np.min(self.means + 3 * cov_ele, 0)]),
                              0).astype(int)

        x, y = np.meshgrid(np.linspace(x_min, x_max, (x_max - x_min) * 5),
                           np.linspace(y_min, y_max, (y_max - y_min) * 5))
        grid = np.column_stack((x.ravel(), y.ravel()))

        fig = go.Figure()

        pdf_values = np.zeros(grid.shape[0])
        for i in range(self.Nm):
            component_pdf = multivariate_normal(self.means[i], np.diag(self.stds[i]))
            pdf_values += component_pdf.pdf(grid)

        pdf_values = pdf_values.reshape(x.shape)

        fig.add_trace(go.Surface(x=x, y=y, z=pdf_values, colorscale='viridis', showscale=False))

        fig.update_layout(
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='PDF',
                aspectratio=dict(x=1, y=1, z=0.2),
                camera=dict(
                    eye=dict(x=1, y=1, z=0.7),
                    center=dict(x=0, y=0, z=0),
                )
            ),
            title='3D Gaussian Mixture Model Surface Plot with Components'
        )

        fig.show()



def GaussianFolding1D(F, N, Nm, P):
    folded = np.zeros(F)
    for _ in range(F):
        gm = GaussianMixture(N, Nm)
        samples = gm.sample(P)
        folded[_] = samples

    return folded