"""Opt-in exact quadratic-field pairs over the frozen learned rational ALU."""
import numpy as np

from discrete_fraction_runtime import presence
from expression_eval import Unsupported
from four_op_register_runtime import execute
from learned_gauss_three import ERR
from learned_unsigned_root import isqrt_bits


def _immutable(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


class RadicalField:
    """Operate on canonical bit-register pairs (u, v) representing u + v√D.

    Input scalars to embed/apply are canonical learned registers. Construction
    itself canonicalizes and validates D. Values are never decoded to host
    integers. Shared counters include D's canonicalization but not sqrt bits.
    """

    def __init__(self, D, backend, routes, *, fast=False):
        if type(fast) is not bool:
            raise ValueError("expected boolean fast mode")
        self.fast=False
        self.skips=0
        if (not isinstance(D, (tuple, list)) or len(D) != 3 or not isinstance(D[1], np.ndarray)
                or D[1].ndim != 1 or not 1 <= len(D[1]) <= 30):
            raise ValueError("expected an unsigned-width rational radicand register")
        self.width = len(D[1])
        self.backend = backend
        self.tables = backend[0]
        self.tables.validate()
        self.routes = routes
        self.calls = 0
        self.counts = dict(add=0, subtract=0, multiply=0, divide=0)
        n = np.zeros(self.width, dtype=np.uint8)
        d = n.copy()
        d[-1] = 1
        self.zero_reg = 0, _immutable(n), _immutable(d)
        self.one_reg = 0, _immutable(d), _immutable(d)
        self.zero = self.zero_reg, self.zero_reg
        self.one = self.one_reg, self.zero_reg
        self._register(D)
        if D[0] or self._zero(D):
            raise Unsupported("radical_nonpositive_radicand")
        self.D = self.rational(3, D, self.one_reg)
        if self.D[0] or self._zero(self.D):
            raise Unsupported("radical_nonpositive_radicand")
        probe = isqrt_bits(np.stack(self.D[1:]), self.tables)
        if not (probe["status"] == 1).all():
            raise Unsupported("radical_radicand_check_failed")
        if probe["perfect"].all():
            raise Unsupported("radical_square_radicand")
        self.fast=fast

    def _register(self, z):
        if (not isinstance(z, (tuple,list)) or len(z)!=3
                or not isinstance(z[0], (int,bool,np.integer,np.bool_)) or z[0] not in (0,1)
                or any(not isinstance(x,np.ndarray) or x.shape!=(self.width,) or x.dtype.kind not in "biu"
                       or np.any((x!=0)&(x!=1)) for x in z[1:])):
            raise ValueError("malformed rational field register")

    def _zero(self, z):
        return not bool(presence(z[1][None].astype(np.uint8, copy=False), self.tables)[0])

    def embed(self, reg):
        self._register(reg)
        if not presence(reg[2][None].astype(np.uint8,copy=False), self.tables)[0]:
            raise Unsupported("zero_denominator")
        return (int(reg[0]), _immutable(reg[1]), _immutable(reg[2])), self.zero_reg

    def _valid_scalar(self, reg):
        self._register(reg)
        if not presence(reg[2][None].astype(np.uint8,copy=False),self.tables)[0]:
            raise Unsupported("zero_denominator")

    def is_zero(self, pair):
        return all(self._zero(reg) for reg in pair)

    def equal(self, lhs, rhs):
        return all(a[0] == b[0] and np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2])
                   for a,b in zip(lhs,rhs,strict=True))

    @staticmethod
    def _same(a,b):
        return a[0]==b[0] and np.array_equal(a[1],b[1]) and np.array_equal(a[2],b[2])

    def rational(self, op, lhs, rhs):
        if not isinstance(op,(int,np.integer)) or isinstance(op,(bool,np.bool_)) or not 0<=op<=3:
            raise ValueError("bad rational ALU opcode")
        self._register(lhs); self._register(rhs)
        if self.fast:
            if any(not presence(v[2][None].astype(np.uint8,copy=False),self.tables)[0] for v in (lhs,rhs)):
                raise Unsupported("zero_denominator")
            z=None
            if op==0:
                if self._same(lhs,self.zero_reg):z=rhs
                elif self._same(rhs,self.zero_reg):z=lhs
            elif op==1:
                if self._same(lhs,rhs):z=self.zero_reg
                elif self._same(rhs,self.zero_reg):z=lhs
            elif op==2:
                if self._same(lhs,self.zero_reg) or self._same(rhs,self.zero_reg):z=self.zero_reg
                elif self._same(lhs,self.one_reg):z=rhs
                elif self._same(rhs,self.one_reg):z=lhs
            elif self._same(rhs,self.one_reg):z=lhs
            if z is not None:
                self.skips+=1
                return int(z[0]),_immutable(z[1]),_immutable(z[2])
        sign = np.asarray([[lhs[0],rhs[0]]], dtype=np.uint8)
        num,den = (np.stack((lhs[j],rhs[j]))[None] for j in (1,2))
        program = np.asarray([[[op,0,1]]], dtype=np.int16)
        self.calls += 1
        self.counts[("add","subtract","multiply","divide")[op]] += 1
        s,n,d,c,_,_ = execute(sign,num,den,program,self.backend,self.routes)
        if c[0] != 1:
            raise Unsupported(ERR[int(c[0])])
        return int(s[0]), _immutable(n[0]), _immutable(d[0])

    def add(self, lhs, rhs):
        u,v = lhs; a,b = rhs
        return self.rational(0,u,a), self.rational(0,v,b)

    def sub(self, lhs, rhs):
        u,v = lhs; a,b = rhs
        return self.rational(1,u,a), self.rational(1,v,b)

    def mul(self, lhs, rhs):
        u,v = lhs; a,b = rhs
        q = self.rational
        if self.fast and self._zero(b):
            self._valid_scalar(b)
            return q(2,u,a),q(2,v,a)
        if self.fast and self._zero(v):
            self._valid_scalar(v)
            return q(2,u,a),q(2,u,b)
        return (q(0,q(2,u,a),q(2,self.D,q(2,v,b))),
                q(0,q(2,u,b),q(2,v,a)))

    def div(self, lhs, rhs):
        u,v = lhs; a,b = rhs
        if self.is_zero(rhs):
            raise Unsupported("division_by_zero")
        q = self.rational
        if self.fast and self._zero(b):
            self._valid_scalar(b)
            return q(3,u,a),q(3,v,a)
        norm = q(1,q(2,a,a),q(2,self.D,q(2,b,b)))
        if self._zero(norm):
            raise Unsupported("radical_zero_norm")
        return (q(3,q(1,q(2,u,a),q(2,self.D,q(2,v,b))),norm),
                q(3,q(1,q(2,v,a),q(2,u,b)),norm))

    def apply(self, op, lhs, rhs):
        if not isinstance(op,(int,np.integer)) or isinstance(op,(bool,np.bool_)) or not 0<=op<=3:
            raise ValueError("bad radical ALU opcode")
        if self.fast:
            for z in (*lhs,*rhs):
                self._valid_scalar(z)
        return (self.add,self.sub,self.mul,self.div)[op](lhs,rhs)
