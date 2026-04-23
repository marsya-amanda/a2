import math

headers = {
    0: "age",
    1: "anaemia",
    2: "CPK",
    3: "diabetes",
    4: "ejection_fraction",
    5: "high_blood_pressure",
    6: "platelets", 
    7: "serum_creatinine",
    8: "serum_sodium",
    9: "sex",
    10: "smoking",
    11: "class"
}

def get_tables(train_contents: str, test_contents):
    train = train_contents.strip().split("\n")
    test = test_contents.strip().split("\n")
    train_table = []
    test_table = []

    for line in train:
        newline = line.strip().split(",")
        train_table.append(newline)
    
    if not train_table:
        return None

    for line in test:
        newline = line.strip().split(",")
        test_table.append(newline)

    if not test_table:
        print("no test")
        return None
    
    return train_table, test_table

def split_table(table: list[list]):
    inputs = []
    output = []
    for i in range(len(table)):
        inputs.append(table[i][:-1])
        output.append(table[i][-1])
    return inputs, output

def entropy(vec):
    total = len(vec)
    occ = {}
    for value in vec:
        if value == '' or value is None:
            continue
        occ[value] = occ.get(value, 0) + 1
    return -sum((c/total) * math.log2(c/total) for c in occ.values())

def information_gain(subset: list, outcomes:list, feature_index):
    total_entropy = entropy(outcomes)
    total = len(outcomes)

    branch = {}
    for i in range(len(subset)):
        if branch.get(subset[i][feature_index]) is None:
            branch[subset[i][feature_index]] = []
        outcome = outcomes[i]
        branch[subset[i][feature_index]].append(outcome)

    weighted_entropy = 0
    for branch in branch.values():
        weighted_entropy += (len(branch) / total) * entropy(branch)

    return total_entropy - weighted_entropy

class Node:
    def __init__(self, attribute=None, outcome=None, most_common=None):
        self.attribute = attribute
        self.outcome = outcome
        self.children = {}
        self.most_common = most_common

def get_majority(outcome):
    occ = {}
    for o in outcome:
        occ[o] = occ.get(o, 0) + 1
    most_common = max(occ, key = occ.get)
    if list(occ.values()).count(occ[most_common]) > 1:
        return "died"
    return most_common

def build_decision_tree(subset, outcome, attribute_indexes) -> Node:
    # base case: if pure class or no more features to split on
    if len(set(outcome)) == 1: # pure
        return Node(outcome=outcome[0])
    
    most_common = get_majority(outcome)
    if not attribute_indexes:
        # take majority. if tie, = "died"
        return Node(outcome=most_common)
    
    # step 1: select best attribute
    info_gain = [(information_gain(subset, outcome, i), i) for i in attribute_indexes]
    _, best_attr = max(info_gain, key=lambda x: x[0])
    node = Node(attribute=best_attr, most_common=most_common)
    
    # step 2: examples to subsets, one for each branch from node
    next_subsets = {} # format: attribute_val: (x subset, y subs)
    for i in range(len(subset)):
        # ex: if attribute value is blood_pressure=High, then create a dict entry for that value (represents a branch)
        v = subset[i][best_attr]
        if next_subsets.get(v) is None:
            next_subsets[v] = ([], [])
        next_subsets[v][0].append(subset[i])
        next_subsets[v][1].append(outcome[i])

    # step 3: recurse
    remaining_attributes = [a for a in attribute_indexes if a != best_attr]

    for val, (subX, subY) in next_subsets.items():
        node.children[val] = build_decision_tree(subX, subY, remaining_attributes)

    return node

def __str__tree(node: Node, string="", depth=0):
    indent = "\n" + "|  " * depth

    if node.outcome is not None:
        return f": {node.outcome}"

    attr_name = headers.get(node.attribute) if node.attribute in headers else f"feature{node.attribute}"
    result = ""

    for val, child in node.children.items():
        result += f"{indent}{attr_name} = {val}"
        result += __str__tree(child, depth=depth + 1)

    return result

def predict_one(node: Node, input: list):
    while node.outcome is None:
        v = input[node.attribute] # get value of that attribute
        if v not in node.children:
            return node.most_common
        node = node.children[v]
    return node.outcome

def __str__predict_one(node, input: list):
    print(f"input: {input}")
    while node.outcome is None:
        v = input[node.attribute] # get value of that attribute
        print(f"v: {v}")
        print(node.children)
        if v not in node.children:
            print(f"v not found")
            return "died"
        node = node.children[v]
    print(node.outcome + "\n")
    return node.outcome


def predict_all(train_contents, test_contents, do_print=0):
    train_table, test_table = get_tables(train_contents, test_contents)
    train_data, outcomes = split_table(train_table)
    attribute_indexes = list(range(len(train_data[0])))

    tree = build_decision_tree(train_data, outcomes, attribute_indexes)
    # print(__str__tree(tree))
    __str__predict_one(tree, test_table[9])
    # __str__predict_one(tree, test_table[12])
    # __str__predict_one(tree, test_table[21])
    
    res = []

    for vec in test_table:
        predicted = predict_one(tree, vec)
        if predicted is None:
            predicted = "died"
        res.append(predicted)

    if do_print:
        print(__str__tree(node=tree))

    return res


"""
problem: different data set
input: ['[40-50]', 'no', 'very-high', 'no', 'low', 'yes', 'normal', 'low', 'normal', 'F', 'no']
v: low
v not found

input: ['[51-60]', 'yes', 'very-high', 'no', 'normal', 'yes', 'normal', 'normal', 'normal', 'M', 'yes']
v: normal
v: normal
v: [51-60]
v: very-high
v not found

input: ['[40-50]', 'no', 'high', 'yes', 'low', 'no', 'very-high', 'normal', 'normal', 'M', 'yes']
v: normal
v: low
v: [40-50]
v: very-high
v not found

"""