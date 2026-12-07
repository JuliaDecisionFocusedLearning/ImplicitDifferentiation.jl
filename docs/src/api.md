```@meta
CollapsedDocStrings = true
```

# API reference

## Public

```@docs
ImplicitDifferentiation
```

### Main entry point

```@docs
ImplicitFunction
```

### Settings

```@docs
MatrixRepresentation
OperatorRepresentation
```

### Linear solvers

```@docs
AbstractSolver
IterativeLinearSolver
IterativeLeastSquaresSolver
DirectLinearSolver
```

### Linear solver interface

```@docs
ImplicitDifferentiation.solve
ImplicitDifferentiation.needs_adjoint
ImplicitDifferentiation.prepare_operator
ImplicitDifferentiation.solve_batch
```

## Internals

```@autodocs
Modules = [ImplicitDifferentiation]
Public = false
```
