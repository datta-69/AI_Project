import unittest

from backend.app.services.rate_limiter import (
    InMemorySlidingWindowLimiter,
    RedisSlidingWindowLimiter,
)


class InMemorySlidingWindowLimiterTests(unittest.TestCase):
    def test_limit_expiry_boundary_and_key_isolation(self):
        limiter = InMemorySlidingWindowLimiter(window_seconds=10)

        self.assertTrue(limiter.allow("api", 2, now=100))
        self.assertTrue(limiter.allow("api", 2, now=101))
        self.assertFalse(limiter.allow("api", 2, now=109))
        self.assertTrue(limiter.allow("api", 2, now=110))
        self.assertTrue(limiter.allow("other", 1, now=109))


class RedisSlidingWindowLimiterTests(unittest.TestCase):
    def test_uses_one_atomic_redis_script_for_each_decision(self):
        class FakeRedis:
            def __init__(self):
                self.calls = []

            def eval(self, *args):
                self.calls.append(args)
                return 1

        client = FakeRedis()
        limiter = RedisSlidingWindowLimiter(
            "redis://localhost",
            window_seconds=10,
            client=client,
        )

        self.assertTrue(limiter.allow("api", 3, now=100))

        self.assertEqual(len(client.calls), 1)
        script, key_count, redis_key, cutoff, limit, member, now, ttl = client.calls[0]
        self.assertEqual(key_count, 1)
        self.assertEqual(redis_key, "promptshield:ratelimit:api")
        self.assertEqual(cutoff, 90)
        self.assertEqual(limit, 3)
        self.assertTrue(member.startswith("100.0:"))
        self.assertEqual(now, 100)
        self.assertEqual(ttl, 15)
        self.assertIn('redis.call("ZCARD", key)', script)
        self.assertIn('redis.call("ZADD", key, now, member)', script)

    def test_falls_back_to_in_memory_when_redis_fails(self):
        class UnavailableRedis:
            def eval(self, *_args):
                raise ConnectionError("Redis unavailable")

        limiter = RedisSlidingWindowLimiter(
            "redis://localhost",
            client=UnavailableRedis(),
            fallback=InMemorySlidingWindowLimiter(),
        )

        self.assertTrue(limiter.allow("api", 1, now=100))
        self.assertFalse(limiter.allow("api", 1, now=101))


if __name__ == "__main__":
    unittest.main()
