use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

pub fn encrypt_data(data: &[u8], key: &[u8; 32]) -> Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| Error::Crypto(format!("Failed to create cipher: {}", e)))?;
    
    let nonce_bytes = derive_nonce(data);
    let nonce = Nonce::from_slice(&nonce_bytes);
    
    cipher
        .encrypt(nonce, data)
        .map_err(|e| Error::Crypto(format!("Encryption failed: {}", e)))
}

pub fn decrypt_data(data: &[u8], key: &[u8; 32]) -> Result<Vec<u8>> {
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| Error::Crypto(format!("Failed to create cipher: {}", e)))?;
    
    if data.len() < 12 {
        return Err(Error::Crypto("Data too short for decryption".into()));
    }
    
    let nonce = Nonce::from_slice(&data[..12]);
    let ciphertext = &data[12..];
    
    cipher
        .decrypt(nonce, ciphertext)
        .map_err(|e| Error::Crypto(format!("Decryption failed: {}", e)))
}

fn derive_nonce(data: &[u8]) -> [u8; 12] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hasher.update(b"stw-ta-nonce");
    let hash = hasher.finalize();
    
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&hash[..12]);
    nonce
}

pub fn derive_key(password: &str, salt: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(password.as_bytes());
    hasher.update(salt);
    
    for _ in 0..100000 {
        let result = hasher.finalize_reset();
        hasher.update(result);
        hasher.update(salt);
    }
    
    let hash = hasher.finalize();
    let mut key = [0u8; 32];
    key.copy_from_slice(&hash);
    key
}

pub fn compute_hash(data: &[u8]) -> [u8; 32] {
    let hash = blake3::hash(data);
    *hash.as_bytes()
}

pub fn verify_hash(data: &[u8], expected: &[u8; 32]) -> bool {
    let actual = compute_hash(data);
    actual == *expected
}
