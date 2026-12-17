import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 rounded-xl text-xs font-semibold transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#5BC8C4] disabled:pointer-events-none disabled:opacity-50 cursor-pointer",
  {
    variants: {
      variant: {
        default: "bg-[#5BC8C4] text-[#1D2F49] hover:bg-[#4db8b4] shadow-sm",
        navy: "bg-[#1D2F49] text-white hover:bg-[#273f62] shadow-sm",
        outline:
          "border border-[var(--mp-border)] bg-[var(--mp-surface-alt)] text-[var(--mp-text)] hover:border-[#5BC8C4]",
        ghost: "text-[var(--mp-muted)] hover:bg-[var(--mp-surface-alt)] hover:text-[var(--mp-text)]",
      },
      size: {
        default: "h-9 px-4 py-2",
        sm: "h-8 px-3",
        xs: "h-7 px-2.5 text-[11px]",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export function Button({ className, variant, size, ...props }: ButtonProps) {
  return <button className={cn(buttonVariants({ variant, size }), className)} {...props} />;
}
