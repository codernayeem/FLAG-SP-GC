"""tailor_v1: face-voice heads trained on the tailor_v0 embedding caches.

Modules:
  data      load caches by sha1, identity tables over every source, dev pair lists
  split     held-out identities and local CV trial lists (heard / unheard proxy x no_gender / gender)
  model     projection towers + shared identity classifier
  train     GPU training loop
  score     similarity scoring (+ optional normalisation steps)
  estimate  dev zip + ground-truth estimator wrapper
  run       one config -> CV table, dev zip, estimator table, results row
"""
