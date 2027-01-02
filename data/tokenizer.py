from typing import List


class Solution:
    def get_merges(self, corpus: str, num_merges: int) -> List[List[str]]:
        # 1. Split corpus into a list of individual characters
        # 2. For each merge step:
        #    a. Count frequency of all adjacent token pairs
        #    b. Find the most frequent pair (break ties lexicographically)
        #    c. Merge all non-overlapping occurrences left to right
        #    d. Record the merge as [token_a, token_b]
        # 3. Return the list of merges performed
        tokens = [token for token in corpus]
        pairs = []

        for _ in range(num_merges):
            counts = dict()
            # count frequency of all adjacent teken pairs
            for i in range(len(tokens)-1):
                if (tokens[i], tokens[i+1]) in counts:
                    counts[(tokens[i], tokens[i+1])] += 1
                else:
                    counts[(tokens[i], tokens[i+1])] = 1
            
            # find the most frequent pair
            sorted_pairs = sorted(counts.keys())
            max_ = 0
            to_merge = None
            for token_pair in sorted_pairs:
                if max_ < counts[token_pair]:
                    to_merge = token_pair
                    max_ = counts[token_pair]
            
            # merge all non-overlapping occurences left to right
            new_tokens = []
            to_skip = 0
            for i in range(len(tokens)):
                if to_skip:
                    to_skip = 0
                elif tokens[i] == to_merge[0] and tokens[i+1] == to_merge[1]:
                    new_tokens.append("".join(to_merge))
                    i+=1
                    to_skip = 1
                else:
                    new_tokens.append(tokens[i])
            
            # record the merge
            pairs.append(to_merge)
            tokens = new_tokens
        return pairs


            
                
            
                
