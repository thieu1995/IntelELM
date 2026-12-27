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
