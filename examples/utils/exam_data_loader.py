#!/usr/bin/env python
# Created by "Thieu" at 22:28, 14/08/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %                                                    
#       Github: https://github.com/thieu1995        %                         
# --------------------------------------------------%

from intelelm import get_dataset

# An unknown dataset raises ValueError with the list of available datasets.
try:
    get_dataset("unknown")
except ValueError as error:
    print(error)

data = get_dataset("Arrhythmia")
data.split_train_test(test_size=0.2)

print(data.X_train[:2].shape)
print(data.y_train[:2].shape)
