const { createClient } = require('redis');

let redisClient = null;
let redisConnecting = false;
let redisAvailable = false;

const getRedisClient = async () => {
  if (redisAvailable && redisClient) return redisClient;
  if (redisConnecting) return null;
  if (!process.env.REDIS_URL) return null;

  redisConnecting = true;
  try {
    redisClient = createClient({ url: process.env.REDIS_URL });
    redisClient.on('error', (err) => {
      console.warn('[Cache] Redis error:', err.message);
      redisAvailable = false;
    });
    await redisClient.connect();
    redisAvailable = true;
    console.log('[Cache] Connected to Redis');
    return redisClient;
  } catch (err) {
    console.warn(`[Cache] Redis unavailable, using in-memory fallback: ${err.message}`);
    redisClient = null;
    redisAvailable = false;
    return null;
  } finally {
    redisConnecting = false;
  }
};

class CacheManager {
  constructor(prefix) {
    this.prefix = prefix;
    this.memoryCache = new Map();
  }

  _key(key) {
    return `${this.prefix}:${key}`;
  }

  async getFromCache(key) {
    const client = await getRedisClient();
    if (client) {
      try {
        const raw = await client.get(this._key(key));
        return raw ? JSON.parse(raw) : null;
      } catch (err) {
        console.warn(`[Cache] Redis get error for ${this._key(key)}: ${err.message}`);
      }
    }

    // In-memory fallback
    const item = this.memoryCache.get(key);
    if (!item) return null;
    if (Date.now() - item.timestamp > item.ttl * 1000) {
      this.memoryCache.delete(key);
      return null;
    }
    return item.data;
  }

  async setCache(key, data, ttlSeconds = 300) {
    const client = await getRedisClient();
    if (client) {
      try {
        await client.set(this._key(key), JSON.stringify(data), { EX: ttlSeconds });
        return;
      } catch (err) {
        console.warn(`[Cache] Redis set error for ${this._key(key)}: ${err.message}`);
      }
    }

    // In-memory fallback
    this.memoryCache.set(key, { data, timestamp: Date.now(), ttl: ttlSeconds });
  }

  async clearCache() {
    const client = await getRedisClient();
    if (client) {
      try {
        const keys = [];
        for await (const key of client.scanIterator({ MATCH: `${this.prefix}:*` })) {
          keys.push(key);
        }
        if (keys.length > 0) await client.del(keys);
      } catch (err) {
        console.warn(`[Cache] Redis clear error: ${err.message}`);
      }
    }
    this.memoryCache.clear();
  }

  async getStats() {
    const client = await getRedisClient();
    let redisKeyCount = 0;
    if (client) {
      try {
        for await (const _ of client.scanIterator({ MATCH: `${this.prefix}:*` })) {
          redisKeyCount++;
        }
      } catch {
        // ignore
      }
    }
    return {
      mode: redisAvailable ? 'redis' : 'memory',
      keyCount: redisAvailable ? redisKeyCount : this.memoryCache.size,
      prefix: this.prefix
    };
  }
}

// For testing: reset the shared Redis state
CacheManager._resetRedis = () => {
  redisClient = null;
  redisConnecting = false;
  redisAvailable = false;
};

CacheManager._isRedisAvailable = () => redisAvailable;

module.exports = CacheManager;
