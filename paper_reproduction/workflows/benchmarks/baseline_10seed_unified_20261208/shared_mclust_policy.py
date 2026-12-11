"""Common annotation-free policy for native mclust numerical failures."""
POLICY={
 'default_attempt':'Native mclust EEE with the fixed embedding, configured G and algorithm seed.',
 'validity':'Non-NULL fit, one finite classification per observation, and finite selected BIC; occupied K may be below configured G.',
 'fallback_trigger':'Default fit invalid by the stated numerical criteria only.',
 'fallback_attempt':'Reset the same seed and retry EEE with initialization=list(subset=seq_len(nrow(x))); retain installed hcModelName VVV and hcUse SVD defaults.',
 'selection':'Accept the first valid fit; no annotation-based selection, alternate K, jitter, backend switch, or seed search.',
}
