def get_token_pairs(token):
  """
  Extract all consecutive character/token pairs from a token.
  For example: ['t','h','e'] -> [('t','h'), ('h','e')]
  """
  pairs = []
  for i in range(len(token)-1):
    pairs.append(token[i:i+2])
  return pairs


def get_max_freq(pairs):
  """
  Find the most frequently occurring pair in the token sequence.
  Returns the pair that appears most often, or None if no pairs exist.
  """
  max_freq = 1
  max_freq_pair = None

  # Count occurrences of each pair
  freq = {}
  for pair in pairs:
    if pair in freq: 
      freq[pair] += 1
      # Update the max when we find a more frequent pair
      if freq[pair] > max_freq:
        max_freq_pair = pair 
        max_freq = freq[pair]
    else: 
      freq[pair] = 1
  
  return max_freq_pair


def compress(token, max_freq_pair, id):
  """
  Replace all occurrences of max_freq_pair with a new id (merge step).
  This is the core operation of BPE: combining the most common pair into a new token.
  """
  new_parts = []
  i = 0
  while i < len(token):
    # Handle last token (can't form a pair with nothing after it)
    if i==len(token)-1: 
      new_parts.append(token[i])
    else:
      # If we find the pair to merge, replace it with the new id
      if token[i:i+2] == max_freq_pair:
        new_parts.append(id)
        i += 1  # Skip the next token since we merged both
      else:
        new_parts.append(token[i])
    i+=1
  return new_parts


class Encoder:
  """
  Byte Pair Encoding (BPE) Encoder.
  Iteratively merges the most common character/token pairs into new tokens.
  
  Attributes:
    cache: stores already-encoded tokens to avoid re-encoding
    id_list: maps each new token ID to its constituent pair (for decoding)
    id: counter for creating unique IDs for merged pairs
  """
  
  def __init__(self):
    self.cache = {}  # Memoization cache for tokenized sequences
    self.id_list = {}  # Maps ID -> (subtoken1, subtoken2) for reconstruction
    self.id = 256  # Counter for assigning IDs to new merged tokens

  def bpe(self, token):
    """
    Apply BPE algorithm to a token.
    Iteratively finds and merges the most frequent pair until no more pairs exist.
    
    Args:
      token: input token (tuple of characters)
    
    Returns:
      tuple: encoded token with merged pairs replaced by IDs
    """
    # Return cached result if already encoded
    if token in self.cache:
      return token

    word = tuple(token)

    # Iteratively merge the most frequent pair
    while True:
      pairs = get_token_pairs(word)
      max_freq_pair = get_max_freq(pairs)
      
      # Stop when no more mergeable pairs exist
      if max_freq_pair is None: 
        break
      else: 
        # Record this merge: ID maps to the pair it replaces
        self.id_list[self.id] = max_freq_pair
      
      # Perform the merge: replace all occurrences of max_freq_pair with new ID
      new_word = compress(word, max_freq_pair, self.id)
      self.id += 1
      word = tuple(new_word)
    
    # Cache and return the final encoded token
    self.cache[token] = word
    return word

  def resolve(self, token):
    """
    Recursively decode a token ID back to its original character string.
    
    Args:
      token: can be a string (base character) or int (merged pair ID)
    
    Returns:
      str: the decoded character(s) or string
    """
    # Base case: if token is already a string, return it
    if isinstance(token, str): 
        return token
    
    # Recursive case: lookup the pair this ID represents
    parts = self.id_list[token]
    
    # Recursively resolve each part of the pair
    r = [self.resolve(part) for part in parts]
    
    # Combine resolved parts back into a string
    token = ''.join(r)
    return token    

  def tokenize(self, text):
    """
    Tokenize text using BPE.
    
    Args:
      text: input string
    
    Returns:
      list: tokens (merged IDs and/or characters)
    """
    # Start by splitting text into individual characters
    tokens = tuple(text)
    
    # Apply BPE encoding
    new_tokens = self.bpe(tokens)
    
    # Resolve each encoded token back to readable strings
    resolved_tokens = []
    for i in range(len(new_tokens)):
      resolved_tokens.append(self.resolve(new_tokens[i]))
    
    return resolved_tokens


# === Example Usage ===
encoder = Encoder()

sentences = [
    "Scooby-Doo, where are you, where are you, where are you?",
    "Zoinks! Zoinks! Like, like, like, man, we found a clue!",
    "The cat in the hat in the hat sat on the mat",
    "Buffalo buffalo buffalo buffalo buffalo buffalo buffalo",
    "Mama mama made me milk, milk, milk in the morning",
    "Humpty Dumpty sat sat sat on a wall, wall, wall",
    "She sells seashells, seashells, seashells by the seashore",
    "To be or not to be, to be or not to be",
    "It was the best of times, the best of times, the best of times",
    "Rain rain go away, rain rain go away, come another day",
]

for sentence in sentences:
  print(encoder.tokenize(sentence))