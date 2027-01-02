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
        chars = [char for char in corpus]
        pairs = []

        for merge in range(1, num_merges+1):
            counts = dict()
            # count frequency of all adjacent teken pairs
            for i in range(len(chars)-1):
                if (chars[i], chars[i+1]) in counts:
                    counts[(chars[i], chars[i+1])] += 1
                else:
                    counts[(chars[i], chars[i+1])] = 1
            
            # find the most frequent pair
            # print(counts, sorted(counts.keys()))
            sorted_pairs = sorted(counts.keys())
            max_ = 0
            to_merge = None
            for token_pair in sorted_pairs:
                if max_ < counts[token_pair]:
                    to_merge = token_pair
                    max_ = counts[token_pair]
            
            # merge all non-overlapping occurences left to right
            new_chars = []
            to_skip = 0
            for i in range(len(chars)):
                if to_skip:
                    to_skip = 0
                elif chars[i] == to_merge[0] and chars[i+1] == to_merge[1]:
                    new_chars.append("".join(to_merge))
                    i+=1
                    to_skip = 1
                else:
                    new_chars.append(chars[i])
            
            # record the merge
            pairs.append(to_merge)
            chars = new_chars.copy()
        return pairs


            
                
            
                
