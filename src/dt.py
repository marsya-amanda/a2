from dt_helpers2 import predict_all

def classify_dt(training_file: str = "a2/data/tc.csv", testing_file = "a2/data/tc_test.csv"):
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
    
    return predict_all(train_contents, test_contents)

classify_dt()
tc = ""
heart = ""
with open("a2/data/tc.csv", "r") as f:
    tc = f.read()
with open("a2/data/heart.csv", "r") as f:
    heart = f.read()
# assert tc == heart