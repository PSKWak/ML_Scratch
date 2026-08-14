#%%
import numpy as np
from collections import Counter

class Node:
    def __init__(self,features=None,threshold=None,left=None,right=None,*,value=None):
        self.value = value
        self.features = features
        self.threshold = threshold
        self.left = left
        self.right = right
    def is_leaf(self):
        return self.value is not None
        #If the value attribute is not none then it is leaf node.
        #This method returns True if a value has been assigned to the node, confirming it is a terminal leaf, and False otherwise

class DecisionTree:
    def __init__(self,min_sample_split=2,max_depth=100,n_features=None):
        self.min_samples_split=min_sample_split
        self.max_depth=max_depth
        self.n_features=n_features
        self.root=None
    #stopping criteria of the tree

    def fit(self, X, y):
        self.n_features = X.shape[1] if not self.n_features else min(X.shape[1], self.n_features)
        self.root = self._grow_tree(X, y)
        # If the number of features is not defined in n_features then the features should be minimum of X shape and n_features
        # The no. features should not exceed the actual number of features

    def _grow_tree(self,X,y, depth=0):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        #check stopping criteria
        # 1. max_depth : If the current node reaches the allowed depth it stops splitting
        # 2. n_labels ==1 : If all the sample nodes belong to same class there is no more IG
        # 3. min_sample_split : It ensures a node have sufficient number of samples to justify a split
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        #select random features
        #How many unique features we want to consider at a time
        feat_idxs = np.random.choice(n_feats, self.n_features, replace=False)

        # find the best split
        best_feature, best_thresh = self._best_split(X, y, feat_idxs)



        #split data
        left_idxs,right_idxs = self._split(X[:,best_feature],best_thresh)

        # create child nodes
        left = self._grow_tree(X[left_idxs, : ],y[left_idxs],depth +1 )
        right=  self._grow_tree(X[right_idxs, : ],y[right_idxs],depth +1 )
        return Node(best_feature,best_thresh,left,right)

    def _best_split(self,X,y,feat_idxs):
        best_gain = -1
        split_idx= None
        split_threshold= None

        for feat_idx in feat_idxs:  #Scan all the features to get best features
            X_column = X[:,feat_idx]
            thresholds = np.unique(X_column)

            for thr in thresholds:
                #calculate the info gain
                gain = self.information_gain(y,X_column,thr)

                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_threshold = thr

        return split_idx,split_threshold

    def information_gain(self,y,X_column,threshold):
        #parent entropy
        parent_entropy = self._entropy(y)

        #create children
        left_idxs,right_idxs = self._split(X_column,threshold)

        if len(left_idxs)==0 or len(right_idxs)==0:
            return 0

        #calculate the weighted entropy of children
        n = len(y)
        n_l,n_r = len(left_idxs),len(right_idxs)
        e_l,e_r = self._entropy(y[left_idxs]),self._entropy(y[right_idxs])
        child_entropy = (n_l/n)*e_l + (n_r/n)*e_r

        #calculate IG
        information_gain = parent_entropy - child_entropy
        return information_gain

    def _split(self, X_column, split_thresh):
        left_idxs = np.argwhere(X_column <= split_thresh).flatten()
        right_idxs = np.argwhere(X_column > split_thresh).flatten()
        return left_idxs, right_idxs

    def _entropy(self,y):
        hist = np.bincount(y)  #Like a histogram, ex: [1,2,3,1,2] = [0,2,2,1]
        ps = hist/len(y)  # This calculate p(x)
        return -np.sum([p*np.log(p) for p in ps if p>0])  #Applied entropy formula


    def _most_common_label(self,y): # We calculate leaf value here
        counter = Counter(y)
        value =counter.most_common(1)[0][0]   #returns the most common label in the node
        return value



    #Prediction Function

    def predict(self,X):
        return np.array([self._traverse_tree(x,self.root) for x in X])

    def _traverse_tree(self,x,node):
        if node.is_leaf():
            return node.value

        if x[node.features]<=node.threshold: #we check if the value of the feature is less than or equal to the threshold, we traverse left
            return self._traverse_tree(x,node.left)
        return self._traverse_tree(x,node.right)


