#from knn_helpers import predict_all
from knn_helpers_v2 import predict_all

def classify_knn(training_file: str = "./train.csv", testing_file = "./test.csv", k = 3):
    """
    to classify a new, unlabelled example:
	- find nearest training data example using a *distance measure*
	- return the answer (class) associated with it
    - use the *k* closest example
	- majority voting of the *k* closest examples to take the decision
    - can be used also for regression tasks
    - edge case: check k <= rows
    """
    train_contents = ""
    test_contents = ""
    try:
        with open(training_file, 'r', encoding='utf-8') as file:
            train_contents = file.read()
    except Exception as e:
        print("can't read train file")
        return []
        
    try:
        with open(testing_file, 'r', encoding='utf-8') as file:
            test_contents = file.read()
    except Exception as e:
        print("can't read test file")
        return []
    
    return predict_all(train_contents, test_contents, k)


print(classify_knn())


"""
RANDOM OUTPUTS

-- (1)
neighbours: [(2.0, 0, 'survived'), (2.692582403567252, 1, 'died'), (2.449489742783178, 2, 'survived')]
curr neighbour:  (2.0, 0, 'survived')
new data: [1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
occ: {'survived': 1}
normalised table: [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 'survived'], [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 'died'], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 'survived']]
---
neighbours: [(2.29128784747792, 0, 'survived'), (1.5811388300841898, 1, 'died'), (2.0615528128088303, 2, 'survived')]
curr neighbour:  (1.5811388300841898, 1, 'died')
new data: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
occ: {'died': 1}
normalised table: [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 'survived'], [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 'died'], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 'survived']]
---
neighbours: [(2.0, 0, 'survived'), (2.29128784747792, 1, 'died'), (2.0, 2, 'survived')]
curr neighbour:  (2.0, 0, 'survived')
new data: [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
occ: {'survived': 1}

-- (2)
neighbours: [(2.0615528128088303, 0, 'survived'), (2.23606797749979, 1, 'died'), (2.449489742783178, 2, 'survived')]
curr neighbour:  (2.0615528128088303, 0, 'survived')
new data: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
occ: {'survived': 1}
normalised table: [[0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 'survived'], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 'died'], [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 'survived']]
---
neighbours: [(2.345207879911715, 0, 'survived'), (2.0615528128088303, 1, 'died'), (1.8027756377319946, 2, 'survived')]
curr neighbour:  (1.8027756377319946, 2, 'survived')
new data: [0.5, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
occ: {'survived': 1}
normalised table: [[0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 'survived'], [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 'died'], [1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 'survived']]
---
neighbours: [(1.5, 0, 'survived'), (2.23606797749979, 1, 'died'), (2.449489742783178, 2, 'survived')]
curr neighbour:  (1.5, 0, 'survived')
new data: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
occ: {'survived': 1}




"""