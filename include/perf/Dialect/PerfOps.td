// PerfOps.td — perf dialect MVP op definitions

#ifndef PERF_OPS_TD
#define PERF_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/CommonTypeConstraints.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "perf/Dialect/PerfDialect.td"
include "perf/Dialect/PerfAttrs.td"

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

def Perf_TokenType : TypeDef<PerfDialect, "Token"> {
  let mnemonic = "token";
  let summary = "Happens-before token between side-effecting ops.";
  let genStorageClass = 1;
  let builders = [TypeBuilder<(ins), [{
    return $_get($_ctxt);
  }]>];
}

def Perf_TokenOperand : Type<CPred<"::llvm::isa<::perf::TokenType>($_self)">,
                             "token dependency",
                             "::perf::TokenType"> {
  let builderCall = "$_builder.getType<::perf::TokenType>()";
}

//===----------------------------------------------------------------------===//
// Op base class
//===----------------------------------------------------------------------===//

class Perf_Op<string mnemonic, list<Trait> traits = []> :
    Op<PerfDialect, mnemonic, traits>;

// MemoryEffectOpInterface method declaration helper.
class Perf_MemEffectOp<string mnemonic, list<Trait> traits = []> :
    Perf_Op<mnemonic, traits # [MemoryEffectsOpInterface]> {
  let extraClassDeclaration = [{
    void getEffects(::llvm::SmallVectorImpl<
        ::mlir::SideEffects::EffectInstance<::mlir::MemoryEffects::Effect>>
            &effects);
  }];
}

//===----------------------------------------------------------------------===//
// perf.target_def
//===----------------------------------------------------------------------===//

def Perf_TargetDefOp : Perf_Op<"target_def", [Symbol, NoMemoryEffect]> {
  let summary = "Simulator-level hardware target definition.";
  let description = [{
    The simulator-level hardware target: the executor/link vocabulary the
    simulator consumes directly, with the physical parameters of each
    resource. Produced from an architect-level config.json by
    `perf --config ... --dump-target`; read back by `--target`.

    Example:
      perf.target_def @systolic_npu_v1 #perf.target<...>
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Perf_TargetAttr:$config
  );
  let assemblyFormat = "$sym_name $config attr-dict";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// perf.prior_def
//===----------------------------------------------------------------------===//

def Perf_PriorDefOp : Perf_Op<"prior_def", [Symbol, NoMemoryEffect]> {
  let summary = "Top-level simulation-prior definition (calibration state).";
  let description = [{
    A top-level declaration of simulation priors: calibration corrections
    produced by alignment against RTL ground truth. Shared unchanged
    across design points of the same machine family.

    Example:
      perf.prior_def @gemmini_base #perf.prior<...>
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    Perf_PriorAttr:$config
  );
  let assemblyFormat = "$sym_name $config attr-dict";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// perf.schedule
//===----------------------------------------------------------------------===//

def Perf_ScheduleOp : Perf_Op<"schedule", [NoMemoryEffect]> {
  let summary = "Module-level schedule: per-resource total orders by sched.name.";
  let description = [{
    Declares the execution order of executor ops on in-order resources,
    as an explicit annotation layer separate from the token partial
    order (spec section 0.4). Each entry names one resource instance and
    lists the sched.name identities of its ops in execution order.

    The order given here is a linear extension requirement checked by R3:
    it must not contradict the token partial order. Ops not referenced by
    any entry keep the default block program order (spec section 4.1).

    Example (placed at the top of the module, before the func ops):
      perf.schedule {
        entries = [#perf.schedule_entry<#perf.res<"dma_read", 0>, ["load_b", "load_a"]>]
      }
  }];
  let arguments = (ins
    ArrayAttr:$entries
  );
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// perf.alloc
//===----------------------------------------------------------------------===//

def Perf_AllocOp : Perf_Op<"alloc", [NoMemoryEffect]> {
  let summary = "Compiler-placed static buffer in a #perf.space memory space.";
  let description = [{
    Produces a root buffer: a memref with static shape and a #perf.space
    memory space. Root buffers are the roots of the provenance analysis.
  }];
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// perf.token.init
//===----------------------------------------------------------------------===//

def Perf_TokenInitOp : Perf_Op<"token.init", [NoMemoryEffect]> {
  let summary = "Initial free token for a buffer rotation group.";
  let description = [{
    Creates an unconstrained token used as the starting point of a
    token-carry chain (e.g. buffer rotation via iter_args).
  }];
  let results = (outs Perf_TokenType:$result);
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// perf.dma_load / perf.dma_store
//===----------------------------------------------------------------------===//

def Perf_DmaLoadOp : Perf_MemEffectOp<"dma_load"> {
  let summary = "Async DMA from main memory to an on-chip buffer.";
  let description = [{
    Explicit DMA load from a main-memory memref to an on-chip buffer.
    Direction is fixed by the op name. Placement is given by resource.

    `sched_name` is the optional schedule identity: ops that carry it
    may be referenced by a perf.schedule entry to give their resource a
    non-default execution order.
  }];
  let arguments = (ins
    AnyMemRef:$src,
    AnyMemRef:$dst,
    Variadic<Perf_TokenOperand>:$deps,
    I64Attr:$bytes,
    Perf_ResRefAttr:$resource,
    OptionalAttr<I64Attr>:$page,
    OptionalAttr<I64Attr>:$base_addr,
    OptionalAttr<I64Attr>:$stride,
    OptionalAttr<StrAttr>:$sched_name
  );
  let results = (outs Perf_TokenType:$token);
  let assemblyFormat = [{
    $src `,` $dst (`[` $deps^ `]`)? attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  // C++ getEffects: Read on src, Write on dst.
}

def Perf_DmaStoreOp : Perf_MemEffectOp<"dma_store"> {
  let summary = "Async DMA from an on-chip buffer to main memory.";
  let arguments = (ins
    AnyMemRef:$src,
    AnyMemRef:$dst,
    Variadic<Perf_TokenOperand>:$deps,
    I64Attr:$bytes,
    Perf_ResRefAttr:$resource,
    OptionalAttr<I64Attr>:$page,
    OptionalAttr<I64Attr>:$base_addr,
    OptionalAttr<I64Attr>:$stride,
    OptionalAttr<StrAttr>:$sched_name
  );
  let results = (outs Perf_TokenType:$token);
  let assemblyFormat = [{
    $src `,` $dst (`[` $deps^ `]`)? attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  // C++ getEffects: Read on src, Write on dst.
}

//===----------------------------------------------------------------------===//
// perf.matmul
//===----------------------------------------------------------------------===//

def Perf_MatmulOp : Perf_MemEffectOp<"matmul",
    [AttrSizedOperandSegments]> {
  let summary = "One systolic-array instruction-pair fused into a single op.";
  let description = [{
    Combines the preload phase (fill B/D into the PE weight/accumulator
    slots), the compute phase (stream A past the resident weights,
    accumulating into the PE registers), and an optional writeback phase
    (drain the PE registers to SRAM) into one array occupancy. Replaces
    the old array_init + compute pair.

    `accumulate`: "fresh" — the resident accumulator is seeded by the
    preload phase (zeros synthesized by hardware when D is absent, or
    the D operand when D is present); "continue" — the resident
    accumulator carries over from the previous matmul along the token
    chain.

    The D operand decides the seed source: with accumulate = "fresh",
    D present means seed = D (bias preload, reads SRAM), D absent means
    seed = 0 (synthesized by hardware, no SRAM read). With accumulate =
    "continue", D must be absent; the seed is the resident PE state.

    `writeback`: whether this instruction includes a final writeback
    phase (PE registers → SRAM).

    `activation`: optional output transform applied during writeback.
    Only meaningful when writeback = true.

    `scale`: optional accType → inputType scaling factor. Only
    meaningful when writeback = true.

    `dataflow`: optional override of the configured fixed dataflow.

    Operands: A and B come from spad space; C is the accumulate target in
    acc space (always present, whether or not this instruction carries the
    writeback phase); optional D (bias/preload source) may live in any
    declared memory space and appears after C in the operand list —
    trailing position keeps the parser unambiguous when D is absent. The
    no-D-operand form declares no Read effect on D and produces no RAW
    edge.
  }];
  let arguments = (ins
    AnyMemRef:$a,
    AnyMemRef:$b,
    AnyMemRef:$c,
    Optional<AnyMemRef>:$d,
    Variadic<Perf_TokenOperand>:$deps,
    I64Attr:$m,
    I64Attr:$n,
    I64Attr:$k,
    StrAttr:$accumulate,
    BoolAttr:$writeback,
    OptionalAttr<StrAttr>:$activation,
    OptionalAttr<F32Attr>:$scale,
    OptionalAttr<StrAttr>:$dataflow,
    Perf_ResRefAttr:$resource,
    OptionalAttr<StrAttr>:$sched_name
  );
  let results = (outs Perf_TokenType:$token);
  let assemblyFormat = [{
    $a `,` $b `,` $c (`,` $d^)? (`[` $deps^ `]`)?
      attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  // C++ getEffects: Read on a, b; Read on d when present;
  // Write on c.
}

//===----------------------------------------------------------------------===//
// perf.fence
//===----------------------------------------------------------------------===//

def Perf_FenceOp : Perf_MemEffectOp<"fence"> {
  let summary = "Join point for completion tokens.";
  let description = [{
    Event join: waits for the given completion tokens. This is a
    synchronization side effect, not a no-op; the MemoryEffects
    declaration keeps generic passes (DCE/LICM/reordering) from
    treating it as dead or movable, per the spec section 2.3 discipline
    that token-carrying ops must not be reordered by generic passes.
  }];
  let arguments = (ins Variadic<Perf_TokenOperand>:$tokens);
  let assemblyFormat = "(`[` $tokens^ `]`)? attr-dict";
}

#endif // PERF_OPS_TD
