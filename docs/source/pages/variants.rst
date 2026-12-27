ELM variants
============

Deep ELM with learned representations
-------------------------------------

:class:`~intelelm.model.deep_elm.DeepElmClassifier` and
:class:`~intelelm.model.deep_elm.DeepElmRegressor` train an ELM autoencoder at
each hidden layer. Each autoencoder projects its input through orthogonal
random weights, reconstructs the input using a ridge solve and uses the
transpose of the reconstruction weights as the learned feature projection.
The model centers each layer and scales projections with a training standard
deviation above one before applying the activation. Another ridge solve with an
intercept fits the supervised output. Set ``ae_alpha`` for the reconstruction
penalty and ``alpha`` for the output penalty.

The stacked architecture is described in the
`review by Vásquez-Coronel et al. (2023) <https://doi.org/10.1007/s10462-023-10478-4>`_.
The `2025 hybrid multilayer ELM preprint <https://arxiv.org/abs/2507.08047>`_
illustrates recent use of stacked ELM autoencoders with a fuzzy output stage.
IntelELM uses a ridge output stage for tabular regression and classification.

.. code-block:: python

   from intelelm import DeepElmClassifier, get_dataset
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   data = get_dataset("Iris")
   X_train, X_test, y_train, y_test = data.split_train_test(
       random_state=42, stratify=data.y.ravel(), inplace=False,
   )
   model = make_pipeline(StandardScaler(), DeepElmClassifier(layer_sizes=(24, 12), seed=42))
   model.fit(X_train, y_train.ravel())
   print(model.score(X_test, y_test.ravel()))

Kernel ELM
----------

:class:`~intelelm.model.kernel_elm.KernelElmClassifier` and
:class:`~intelelm.model.kernel_elm.KernelElmRegressor` use the dual formulation of
`Huang et al. (2012) <https://doi.org/10.1109/TSMCB.2011.2168604>`_. They solve
the system with Gram matrix ``K + alpha * I`` once during fitting and predict
with kernel similarities to the training samples. The fitted model stores those
samples, and the Gram matrix needs quadratic memory during training.

The fit is deterministic for fixed data and parameters, so these estimators do
not require a model seed.

.. code-block:: python

   from intelelm import KernelElmClassifier
   from sklearn.datasets import make_moons
   from sklearn.model_selection import train_test_split

   X, y = make_moons(n_samples=200, noise=0.15, random_state=42)
   X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
   model = KernelElmClassifier(gamma=1.5, alpha=0.01).fit(X_train, y_train)
   print(model.score(X_test, y_test))

Effective Non-Random ELM
------------------------

:class:`~intelelm.model.enr_elm.EnrElmRegressor` implements the approximate
regression method from
`De Canditiis and Veglianti (2025) <https://doi.org/10.1007/s00521-025-11519-5>`_.
It computes the Gram matrix of an infinite-width erf network, ranks its
eigenvectors by their projections onto centered targets, and fits an explicit
hidden layer by least squares in the inverse activation space. The
multioutput implementation ranks components by the Euclidean norm of their
projections across targets. Choose ``n_neurons`` to cap the learned width.

The fit is deterministic in a fixed numerical environment. Training needs
quadratic memory for the Gram matrix and cubic time for the eigendecomposition.
Prediction uses the learned weights and the target mean.

.. code-block:: python

   import numpy as np
   from intelelm import EnrElmRegressor
   from sklearn.model_selection import train_test_split

   X = np.linspace(-2, 2, 150).reshape(-1, 1)
   y = 2 + np.sin(X[:, 0])
   X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
   model = EnrElmRegressor(n_neurons=8).fit(X_train, y_train)
   print(model.score(X_test, y_test))
