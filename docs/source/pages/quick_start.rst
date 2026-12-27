Installation
============

IntelELM supports Python 3.8 and later and uses Mealpy 3.1.0 or a compatible 3.x release.

Install from `PyPI <https://pypi.org/project/intelelm/>`_::

   python -m pip install intelelm

To install from a checkout::

   git clone https://github.com/thieu1995/IntelELM.git
   cd IntelELM
   python -m pip install .

Regression with an ELM
======================

Split the built-in diabetes dataset, fit a scaler on the training features and
report test error on the original target scale.

.. code-block:: python

   from intelelm import ElmRegressor, get_dataset
   from sklearn.metrics import mean_squared_error
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   data = get_dataset("diabetes")
   X_train, X_test, y_train, y_test = data.split_train_test(random_state=2, inplace=False)
   model = make_pipeline(StandardScaler(), ElmRegressor(layer_sizes=(32,), seed=42))
   model.fit(X_train, y_train.ravel())
   print(mean_squared_error(y_test.ravel(), model.predict(X_test)) ** 0.5)

Classification with Mealpy
==========================

The classifier preserves the original labels. Probability columns follow
\`\`model.classes_\`\`.

.. code-block:: python

   from intelelm import MhaElmClassifier, get_dataset
   from sklearn.preprocessing import StandardScaler

   data = get_dataset("Iris")
   X_train, X_test, y_train, y_test = data.split_train_test(
       random_state=2, stratify=data.y.ravel(), inplace=False,
   )
   scaler = StandardScaler().fit(X_train)
   model = MhaElmClassifier(
       layer_sizes=(16,), obj_name="BSL", optim="BaseGA",
       optim_params={"epoch": 5, "pop_size": 20}, lb=-10, ub=10, seed=42,
   )
   model.fit(scaler.transform(X_train), y_train.ravel())
   print(model.scores(scaler.transform(X_test), y_test.ravel(), ["AS", "F1S", "BSL"]))

Hyperparameter search
=====================

Specify a scikit-learn scorer such as \`\`neg_mean_squared_error\`\` for regression
searches so that smaller errors rank higher. IntelELM regressors retain RMSE as
the default for their own \`\`score\`\` method.

.. code-block:: python

   from intelelm import ElmRegressor, get_dataset
   from sklearn.model_selection import GridSearchCV, KFold
   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler

   data = get_dataset("diabetes")
   pipeline = make_pipeline(StandardScaler(), ElmRegressor(seed=42))
   search = GridSearchCV(
       pipeline, {"elmregressor__layer_sizes": [(16,), (32,)]},
       scoring="neg_mean_squared_error", cv=KFold(3, shuffle=True, random_state=2),
   )
   search.fit(data.X, data.y.ravel())
   print(search.best_params_)

Reproducibility
===============

* Pass an integer \`\`seed\`\` to the estimator, including \`\`0\`\`. The estimator
  starts from the same random state on each fit. With \`\`seed=None\`\`, each fit
  starts from fresh entropy. IntelELM uses a local NumPy generator and passes the
  seed to Mealpy. A fitted RReLU model keeps the same sampled slopes for prediction.
* Set \`\`random_state\`\` separately on data splits and shuffled CV splitters.
  \`\`AutomatedMhaElmTuner(seed=...)\`\` seeds its model and random search.
  A model seed in the search grid or an explicit search \`\`random_state\`\`
  overrides its respective default.
* \`\`AutomatedMhaElmComparator(seed=...)\`\` assigns the same distinct trial seeds
  to every optimizer and records them in the results. Supply a seeded CV splitter
  if you shuffle folds.
* Record the dataset and split, dependency versions, optimizer options, \`\`mode\`\`
  and \`\`n_workers\`\`. Optimizer trajectories can differ across modes, and BLAS
  implementations or versions can produce small numerical differences. For a
  controlled comparison use a fixed iteration budget and the same environment.
